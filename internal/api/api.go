// Package api is the REST API (Plan.md section 7).
//
// Every /v1 endpoint except health requires an API key (Authorization: Bearer cmk_... or
// X-API-Key). tenant_id, agent_id and the trust ceiling come from the key; user_id names
// the end user the agent acts for (fixed when the key is pinned to a user). Bodies that
// still send tenant_id / agent_id are accepted only when they match the key.
package api

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"runtime/debug"
	"strconv"
	"strings"
	"time"

	"github.com/harshgupta84/chronosmem/internal/app"
	"github.com/harshgupta84/chronosmem/internal/auth"
	"github.com/harshgupta84/chronosmem/internal/db"
	"github.com/harshgupta84/chronosmem/internal/ingest"
	"github.com/harshgupta84/chronosmem/internal/profile"
	"github.com/harshgupta84/chronosmem/internal/retrieval"
	"github.com/harshgupta84/chronosmem/internal/session"
	"github.com/harshgupta84/chronosmem/internal/trust"
	"github.com/harshgupta84/chronosmem/internal/unlearn"
)

// Version of the Go service.
const Version = "0.2.0-go"

type ctxKey struct{}

// Server serves the API.
type Server struct {
	App *app.App
}

// Handler returns the routed, middleware-wrapped handler.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/health", s.health)
	mux.Handle("GET /v1/whoami", s.authed(auth.ScopeRead, s.whoami))
	mux.Handle("POST /v1/memories/ingest", s.authed(auth.ScopeWrite, s.ingest))
	mux.Handle("POST /v1/memories/ingest_session", s.authed(auth.ScopeWrite, s.ingestSession))
	mux.Handle("POST /v1/memories/search", s.authed(auth.ScopeRead, s.search))
	mux.Handle("GET /v1/entities/{entity_id}/timeline", s.authed(auth.ScopeRead, s.entityTimeline))
	mux.Handle("GET /v1/profile", s.authed(auth.ScopeRead, s.profile))
	mux.Handle("DELETE /v1/episodes/{episode_id}", s.authed(auth.ScopeDelete, s.deleteEpisode))
	mux.Handle("DELETE /v1/sources", s.authed(auth.ScopeDelete, s.deleteSource))
	return recoverer(logRequests(mux))
}

// ---------------------------------------------------------------------------------------
// plumbing
// ---------------------------------------------------------------------------------------

type httpError struct {
	status int
	msg    string
}

func (e *httpError) Error() string { return e.msg }

func fail(status int, format string, args ...any) error {
	return &httpError{status, fmt.Sprintf(format, args...)}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}

func writeErr(w http.ResponseWriter, err error) {
	var he *httpError
	switch {
	case errors.As(err, &he):
		writeJSON(w, he.status, map[string]string{"detail": he.msg})
	case errors.Is(err, auth.ErrUnauthenticated):
		w.Header().Set("WWW-Authenticate", "Bearer")
		writeJSON(w, http.StatusUnauthorized, map[string]string{"detail": err.Error()})
	case errors.Is(err, auth.ErrForbidden):
		writeJSON(w, http.StatusForbidden, map[string]string{"detail": err.Error()})
	default:
		slog.Error("request failed", "err", err)
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "internal error"})
	}
}

type handlerFunc func(w http.ResponseWriter, r *http.Request, p *auth.Principal) error

func (s *Server) authed(scope string, h handlerFunc) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := auth.FromHeader(r.Header.Get("Authorization"), r.Header.Get("X-API-Key"))
		if key == "" {
			writeErr(w, auth.ErrUnauthenticated)
			return
		}
		p, err := s.App.Keys.Authenticate(r.Context(), key)
		if err != nil {
			writeErr(w, err)
			return
		}
		if !p.Can(scope) {
			writeErr(w, fmt.Errorf("%w: key lacks the %q scope", auth.ErrForbidden, scope))
			return
		}
		r = r.WithContext(context.WithValue(r.Context(), ctxKey{}, p.KeyID))
		if err := h(w, r, p); err != nil {
			writeErr(w, err)
		}
	})
}

func decode(r *http.Request, limit int64, v any) error {
	body := http.MaxBytesReader(nil, r.Body, limit)
	dec := json.NewDecoder(body)
	if err := dec.Decode(v); err != nil {
		var mbe *http.MaxBytesError
		if errors.As(err, &mbe) {
			return fail(http.StatusRequestEntityTooLarge, "request body too large")
		}
		var te *time.ParseError
		if errors.As(err, &te) {
			return fail(http.StatusUnprocessableEntity, "timestamps must be RFC 3339 with a timezone: %v", err)
		}
		return fail(http.StatusUnprocessableEntity, "invalid JSON body: %v", err)
	}
	return nil
}

type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (r *statusRecorder) WriteHeader(code int) {
	r.status = code
	r.ResponseWriter.WriteHeader(code)
}

func logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rec := &statusRecorder{ResponseWriter: w, status: 200}
		next.ServeHTTP(rec, r)
		slog.Info("http", "method", r.Method, "path", r.URL.Path, "status", rec.status,
			"ms", time.Since(start).Milliseconds())
	})
}

func recoverer(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			if v := recover(); v != nil {
				slog.Error("panic", "value", v, "stack", string(debug.Stack()))
				writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "internal error"})
			}
		}()
		next.ServeHTTP(w, r)
	})
}

func uuid4() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = b[6]&0x0f | 0x40
	b[8] = b[8]&0x3f | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:])
}

func isUUID(s string) bool {
	if len(s) != 36 {
		return false
	}
	for i, c := range s {
		if i == 8 || i == 13 || i == 18 || i == 23 {
			if c != '-' {
				return false
			}
		} else if !strings.ContainsRune("0123456789abcdefABCDEF", c) {
			return false
		}
	}
	return true
}

func validVisibility(v string) bool {
	return v == "private_agent" || v == "shared_user" || v == "shared_org"
}

// identity: who the request acts for, from the key plus the (checked) body claims.
type identity struct {
	TenantID string `json:"tenant_id"`
	UserID   string `json:"user_id"`
	AgentID  string `json:"agent_id"`
}

func (id identity) resolve(p *auth.Principal) (db.Scope, error) {
	if err := p.CheckClaims(id.TenantID, id.AgentID); err != nil {
		return db.Scope{}, err
	}
	user, err := p.ResolveUser(id.UserID)
	if err != nil {
		if errors.Is(err, auth.ErrForbidden) {
			return db.Scope{}, err
		}
		return db.Scope{}, fail(http.StatusUnprocessableEntity, "%v", err)
	}
	return db.Scope{TenantID: p.TenantID, UserID: user, AgentID: p.AgentID}, nil
}

func queryIdentity(r *http.Request) identity {
	q := r.URL.Query()
	return identity{TenantID: q.Get("tenant_id"), UserID: q.Get("user_id"), AgentID: q.Get("agent_id")}
}

// ---------------------------------------------------------------------------------------
// endpoints
// ---------------------------------------------------------------------------------------

func (s *Server) health(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
	defer cancel()
	status := map[string]any{"version": Version, "db": "down", "pgvector": "missing"}
	if err := s.App.Pool.Ping(ctx); err != nil {
		status["error"] = err.Error()
	} else {
		status["db"] = "ok"
		var ok bool
		if err := s.App.Pool.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')`).Scan(&ok); err == nil && ok {
			status["pgvector"] = "ok"
		}
	}
	status["llm"] = s.App.LLM != nil
	status["status"] = "degraded"
	if status["db"] == "ok" && status["pgvector"] == "ok" {
		status["status"] = "ok"
	}
	writeJSON(w, http.StatusOK, status)
}

func (s *Server) whoami(w http.ResponseWriter, r *http.Request, p *auth.Principal) error {
	writeJSON(w, http.StatusOK, map[string]any{"key_id": p.KeyID, "name": p.Name,
		"tenant_id": p.TenantID, "agent_id": p.AgentID, "user_id": p.UserID,
		"max_trust_tier": int(p.MaxTier), "scopes": p.Scopes})
	return nil
}

type ingestIn struct {
	identity
	Content    string     `json:"content"`
	SourceType string     `json:"source_type"`
	OccurredAt *time.Time `json:"occurred_at"`
	TrustTier  *int       `json:"trust_tier"` // can only LOWER the tier
	Visibility string     `json:"visibility"`
	SourceURI  string     `json:"source_uri"`
}

func ingestJSON(res *ingest.Result) map[string]any {
	var errv any
	if res.Error != "" {
		errv = res.Error
	}
	outcomes := res.Outcomes
	if outcomes == nil {
		outcomes = []ingest.OpOutcome{}
	}
	degraded := res.Degraded
	if degraded == nil {
		degraded = []string{}
	}
	return map[string]any{"episode_id": res.EpisodeID, "trust_tier": res.TrustTier,
		"injection_flags": res.InjectionFlags, "extraction": res.Extraction, "error": errv,
		"degraded": degraded, "outcomes": outcomes, "metrics": res.Metrics}
}

func checkTier(t *int) error {
	if t != nil && !trust.Valid(*t) {
		return fail(http.StatusUnprocessableEntity, "trust_tier must be one of 10, 20, 30, 40, 50")
	}
	return nil
}

func (s *Server) ingest(w http.ResponseWriter, r *http.Request, p *auth.Principal) error {
	var in ingestIn
	if err := decode(r, 2<<20, &in); err != nil {
		return err
	}
	scope, err := in.resolve(p)
	if err != nil {
		return err
	}
	switch {
	case strings.TrimSpace(in.Content) == "":
		return fail(http.StatusUnprocessableEntity, "content is required")
	case in.SourceType == "":
		return fail(http.StatusUnprocessableEntity, "source_type is required")
	case in.OccurredAt == nil:
		return fail(http.StatusUnprocessableEntity, "occurred_at must include a timezone")
	}
	if in.Visibility == "" {
		in.Visibility = "shared_user"
	}
	if !validVisibility(in.Visibility) {
		return fail(http.StatusUnprocessableEntity, "visibility must be private_agent, shared_user or shared_org")
	}
	if err := checkTier(in.TrustTier); err != nil {
		return err
	}
	if n := session.EstTokens(in.Content); n > session.MaxEpisodeTokens {
		// Would overflow the embedding window and degrade extraction; split it instead.
		return fail(http.StatusRequestEntityTooLarge, "content is ~%d tokens (max %d per episode); "+
			"send long conversations to /v1/memories/ingest_session", n, session.MaxEpisodeTokens)
	}
	res, err := s.App.Ingest.Ingest(r.Context(), ingest.Request{
		TenantID: scope.TenantID, UserID: scope.UserID, AgentID: scope.AgentID,
		SourceType: in.SourceType, RawContent: in.Content, OccurredAt: *in.OccurredAt,
		Visibility: in.Visibility, SourceURI: in.SourceURI, RequestedTier: in.TrustTier,
		CallerMaxTier: p.MaxTier,
	})
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, ingestJSON(res))
	return nil
}

type turnIn struct {
	Role    string     `json:"role"`
	Content string     `json:"content"`
	At      *time.Time `json:"at"`
}

type sessionIn struct {
	identity
	SourceType  string     `json:"source_type"`
	SessionDate *time.Time `json:"session_date"`
	Turns       []turnIn   `json:"turns"`
	SessionURI  string     `json:"session_uri"`
	TrustTier   *int       `json:"trust_tier"`
	Visibility  string     `json:"visibility"`
}

func (s *Server) ingestSession(w http.ResponseWriter, r *http.Request, p *auth.Principal) error {
	var in sessionIn
	if err := decode(r, 16<<20, &in); err != nil {
		return err
	}
	scope, err := in.resolve(p)
	if err != nil {
		return err
	}
	switch {
	case in.SourceType == "":
		return fail(http.StatusUnprocessableEntity, "source_type is required")
	case in.SessionDate == nil:
		return fail(http.StatusUnprocessableEntity, "session_date and turn timestamps must include a timezone")
	case len(in.Turns) < 1 || len(in.Turns) > 2000:
		return fail(http.StatusUnprocessableEntity, "turns must hold 1 to 2000 items")
	}
	turns := make([]session.Turn, len(in.Turns))
	for i, t := range in.Turns {
		if l := len([]rune(t.Role)); l < 1 || l > 40 {
			return fail(http.StatusUnprocessableEntity, "turns[%d].role must be 1 to 40 characters", i)
		}
		turns[i] = session.Turn{Role: t.Role, Content: t.Content, At: t.At}
	}
	if in.Visibility == "" {
		in.Visibility = "shared_user"
	}
	if !validVisibility(in.Visibility) {
		return fail(http.StatusUnprocessableEntity, "visibility must be private_agent, shared_user or shared_org")
	}
	if err := checkTier(in.TrustTier); err != nil {
		return err
	}
	uri := in.SessionURI
	if uri == "" {
		uri = "session:" + uuid4()
	}
	results, err := s.App.Ingest.IngestSession(r.Context(), ingest.Request{
		TenantID: scope.TenantID, UserID: scope.UserID, AgentID: scope.AgentID,
		SourceType: in.SourceType, Visibility: in.Visibility, SourceURI: uri,
		RequestedTier: in.TrustTier, CallerMaxTier: p.MaxTier,
	}, turns, *in.SessionDate)
	if err != nil {
		return err
	}
	episodes := make([]map[string]any, len(results))
	totals := map[string]float64{"total_ms": 0, "llm_calls": 0, "embedding_calls": 0, "total_tokens": 0}
	for i, res := range results {
		episodes[i] = ingestJSON(res)
		for k := range totals {
			totals[k] += toFloat(res.Metrics[k])
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"session_uri": uri, "episodes": episodes, "totals": totals})
	return nil
}

func toFloat(v any) float64 {
	switch x := v.(type) {
	case float64:
		return x
	case int:
		return float64(x)
	}
	return 0
}

type searchIn struct {
	identity
	Query              string     `json:"query"`
	AsOfValid          *time.Time `json:"as_of_valid"`
	AsOfBelief         *time.Time `json:"as_of_belief"`
	MinTrustTier       *int       `json:"min_trust_tier"`
	TokenBudget        *int       `json:"token_budget"`
	IncludeRawFallback *bool      `json:"include_raw_fallback"`
	Limit              *int       `json:"limit"`
}

func intIn(v *int, def, lo, hi int, name string) (int, error) {
	if v == nil {
		return def, nil
	}
	if *v < lo || *v > hi {
		return 0, fail(http.StatusUnprocessableEntity, "%s must be between %d and %d", name, lo, hi)
	}
	return *v, nil
}

func (s *Server) search(w http.ResponseWriter, r *http.Request, p *auth.Principal) error {
	var in searchIn
	if err := decode(r, 1<<20, &in); err != nil {
		return err
	}
	scope, err := in.resolve(p)
	if err != nil {
		return err
	}
	if strings.TrimSpace(in.Query) == "" {
		return fail(http.StatusUnprocessableEntity, "query is required")
	}
	req := retrieval.Request{TenantID: scope.TenantID, UserID: scope.UserID, AgentID: scope.AgentID,
		Query: in.Query, AsOfValid: in.AsOfValid, AsOfBelief: in.AsOfBelief, IncludeRawFallback: true}
	if req.MinTrustTier, err = intIn(in.MinTrustTier, 0, 0, 50, "min_trust_tier"); err != nil {
		return err
	}
	if req.TokenBudget, err = intIn(in.TokenBudget, 1000, 50, 20000, "token_budget"); err != nil {
		return err
	}
	if req.Limit, err = intIn(in.Limit, 10, 1, 50, "limit"); err != nil {
		return err
	}
	if in.IncludeRawFallback != nil {
		req.IncludeRawFallback = *in.IncludeRawFallback
	}
	res, err := s.App.Search.Search(r.Context(), req, time.Now().UTC())
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, res)
	return nil
}

func minTierParam(r *http.Request) (int, error) {
	v := r.URL.Query().Get("min_trust_tier")
	if v == "" {
		return 0, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 0 || n > 50 {
		return 0, fail(http.StatusUnprocessableEntity, "min_trust_tier must be between 0 and 50")
	}
	return n, nil
}

func (s *Server) entityTimeline(w http.ResponseWriter, r *http.Request, p *auth.Principal) error {
	id := r.PathValue("entity_id")
	if !isUUID(id) {
		return fail(http.StatusUnprocessableEntity, "entity_id must be a UUID")
	}
	scope, err := queryIdentity(r).resolve(p)
	if err != nil {
		return err
	}
	if scope.MinTrustTier, err = minTierParam(r); err != nil {
		return err
	}
	entity, facts, err := db.EntityTimeline(r.Context(), s.App.Pool, scope, id)
	if err != nil {
		return err
	}
	if entity == nil {
		return fail(http.StatusNotFound, "entity not found")
	}
	ids := make([]string, len(facts))
	for i, f := range facts {
		ids[i] = f.ID
	}
	prov, err := db.ProvenanceFor(r.Context(), s.App.Pool, ids)
	if err != nil {
		return err
	}
	for i := range facts {
		facts[i].Provenance = prov[facts[i].ID]
		if facts[i].Provenance == nil {
			facts[i].Provenance = []db.Provenance{}
		}
		facts[i].State = "active"
		if facts[i].SupersededAt != nil {
			facts[i].State = "superseded"
		}
	}
	if facts == nil {
		facts = []db.Fact{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"entity": entity, "timeline": facts,
		"as_of": time.Now().UTC().Format(time.RFC3339Nano)})
	return nil
}

func (s *Server) profile(w http.ResponseWriter, r *http.Request, p *auth.Principal) error {
	scope, err := queryIdentity(r).resolve(p)
	if err != nil {
		return err
	}
	prof, err := profile.Get(r.Context(), s.App.Pool, scope.TenantID, scope.UserID)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, prof)
	return nil
}

func purgeParam(r *http.Request) (bool, error) {
	v := r.URL.Query().Get("purge")
	if v == "" {
		return false, nil
	}
	b, err := strconv.ParseBool(v)
	if err != nil {
		return false, fail(http.StatusUnprocessableEntity, "purge must be true or false")
	}
	return b, nil
}

func (s *Server) deleteEpisode(w http.ResponseWriter, r *http.Request, p *auth.Principal) error {
	id := r.PathValue("episode_id")
	if !isUUID(id) {
		return fail(http.StatusUnprocessableEntity, "episode_id must be a UUID")
	}
	scope, err := queryIdentity(r).resolve(p)
	if err != nil {
		return err
	}
	purge, err := purgeParam(r)
	if err != nil {
		return err
	}
	res, err := unlearn.Episodes(r.Context(), s.App.Pool, scope, []string{id}, purge)
	if err != nil {
		return err
	}
	if len(res.EpisodesDeleted) == 0 {
		return fail(http.StatusNotFound, "episode not found (or already deleted)")
	}
	s.App.AfterUnlearn(context.WithoutCancel(r.Context()), scope.TenantID, scope.UserID)
	writeJSON(w, http.StatusOK, res)
	return nil
}

func (s *Server) deleteSource(w http.ResponseWriter, r *http.Request, p *auth.Principal) error {
	uri := r.URL.Query().Get("source_uri")
	if uri == "" {
		return fail(http.StatusUnprocessableEntity, "source_uri is required")
	}
	scope, err := queryIdentity(r).resolve(p)
	if err != nil {
		return err
	}
	purge, err := purgeParam(r)
	if err != nil {
		return err
	}
	res, err := unlearn.Source(r.Context(), s.App.Pool, scope, uri, purge)
	if err != nil {
		return err
	}
	if len(res.EpisodesDeleted) == 0 {
		return fail(http.StatusNotFound, "no live episodes for that source_uri")
	}
	s.App.AfterUnlearn(context.WithoutCancel(r.Context()), scope.TenantID, scope.UserID)
	writeJSON(w, http.StatusOK, res)
	return nil
}
