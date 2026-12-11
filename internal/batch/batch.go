// Package batch is the bulk loader for benchmark datasets and backfills.
//
// Input: JSONL, one record per line, either a single episode
//
//	{"id": "q1-s3", "tenant_id": "lme", "user_id": "q1", "occurred_at": "2023-05-20T10:00:00Z",
//	 "content": "...", "source_type": "user_chat", "agent_id": "loader"}
//
// or a multi-turn session (chunked exactly like POST /v1/memories/ingest_session)
//
//	{"id": "q1-s4", "tenant_id": "lme", "user_id": "q1", "session_date": "2023-05-21T09:00:00Z",
//	 "turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
//
// Guarantees:
//   - per user: strictly sequential, in time order (supersession depends on order);
//     different users run on parallel goroutines (UsersParallel), which the per-user commit
//     lock makes safe
//   - rate limits: one shared LLM client (pacing + server retryDelay + shared cooldown)
//   - resumable: every unit is appended to a state file; a rerun skips finished units and
//     RE-EXTRACTS failed ones without storing their raw text again
//   - missing embeddings (best-effort failures) are filled at the end
package batch

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/harshgupta84/chronosmem/internal/ingest"
	"github.com/harshgupta84/chronosmem/internal/session"
	"github.com/harshgupta84/chronosmem/internal/trust"
)

// Record is one JSONL line.
type Record struct {
	ID          string     `json:"id"`
	TenantID    string     `json:"tenant_id"`
	UserID      string     `json:"user_id"`
	AgentID     string     `json:"agent_id"`
	SourceType  string     `json:"source_type"`
	Visibility  string     `json:"visibility"`
	TrustTier   *int       `json:"trust_tier"`
	OccurredAt  *time.Time `json:"occurred_at"`
	Content     string     `json:"content"`
	SourceURI   string     `json:"source_uri"`
	SessionDate *time.Time `json:"session_date"`
	SessionURI  string     `json:"session_uri"`
	Turns       []struct {
		Role    string     `json:"role"`
		Content string     `json:"content"`
		At      *time.Time `json:"at"`
	} `json:"turns"`
}

// Unit is one episode to ingest (a plain record, or one chunk of a session).
type Unit struct {
	Key string
	Req ingest.Request
}

// UserKey groups units.
type UserKey struct{ TenantID, UserID string }

// Expand turns records into per-(tenant, user) ordered units of work.
func Expand(records []Record, keepOrder bool, callerMax trust.Tier) (map[UserKey][]Unit, error) {
	type item struct {
		when  time.Time
		n     int
		units []Unit
	}
	per := map[UserKey][]item{}
	for n, r := range records {
		rid := r.ID
		if rid == "" {
			rid = fmt.Sprintf("line%d", n+1)
		}
		common := ingest.Request{TenantID: r.TenantID, UserID: r.UserID, AgentID: r.AgentID,
			SourceType: r.SourceType, Visibility: r.Visibility, RequestedTier: r.TrustTier,
			CallerMaxTier: callerMax}
		if common.AgentID == "" {
			common.AgentID = "loader"
		}
		if common.SourceType == "" {
			common.SourceType = "user_chat"
		}
		if common.Visibility == "" {
			common.Visibility = "shared_user"
		}
		var it item
		if len(r.Turns) > 0 {
			if r.SessionDate == nil {
				return nil, fmt.Errorf("record %s: session_date is required", rid)
			}
			it.when = *r.SessionDate
			uri := r.SessionURI
			if uri == "" {
				uri = "session:" + rid
			}
			turns := make([]session.Turn, len(r.Turns))
			for i, t := range r.Turns {
				turns[i] = session.Turn{Role: t.Role, Content: t.Content, At: t.At}
			}
			for i, c := range session.Plan(turns, *r.SessionDate) {
				req := common
				req.RawContent, req.OccurredAt, req.Context, req.SourceURI = c.Content, c.OccurredAt, c.Context, uri
				it.units = append(it.units, Unit{fmt.Sprintf("%s#%d", rid, i), req})
			}
		} else {
			if r.OccurredAt == nil {
				return nil, fmt.Errorf("record %s: occurred_at is required", rid)
			}
			it.when = *r.OccurredAt
			req := common
			req.RawContent, req.OccurredAt, req.SourceURI = r.Content, *r.OccurredAt, r.SourceURI
			it.units = []Unit{{rid, req}}
		}
		it.n = n
		k := UserKey{r.TenantID, r.UserID}
		per[k] = append(per[k], it)
	}
	out := map[UserKey][]Unit{}
	for k, items := range per {
		if !keepOrder {
			sort.SliceStable(items, func(i, j int) bool { return items[i].when.Before(items[j].when) })
		}
		for _, it := range items {
			out[k] = append(out[k], it.units...)
		}
	}
	return out, nil
}

// ReadJSONL parses a JSONL file.
func ReadJSONL(path string) ([]Record, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []Record
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	line := 0
	for sc.Scan() {
		line++
		b := sc.Bytes()
		if len(trimSpace(b)) == 0 {
			continue
		}
		var r Record
		if err := json.Unmarshal(b, &r); err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
		out = append(out, r)
	}
	return out, sc.Err()
}

func trimSpace(b []byte) []byte {
	for len(b) > 0 && (b[0] == ' ' || b[0] == '\t' || b[0] == '\r') {
		b = b[1:]
	}
	return b
}

// StateRow is one finished unit in the state file.
type StateRow struct {
	Key       string         `json:"key"`
	Status    string         `json:"status"` // ok | failed
	EpisodeID string         `json:"episode_id,omitempty"`
	Error     string         `json:"error,omitempty"`
	Degraded  []string       `json:"degraded,omitempty"`
	Metrics   map[string]any `json:"metrics,omitempty"`
}

// StateFile is an append-only JSONL of finished units; the last line per key wins.
// Goroutine-safe.
type StateFile struct {
	mu   sync.Mutex
	f    *os.File
	done map[string]StateRow
}

// OpenState loads (and opens for append) a state file; "" = in memory only.
func OpenState(path string) (*StateFile, error) {
	s := &StateFile{done: map[string]StateRow{}}
	if path == "" {
		return s, nil
	}
	if b, err := os.ReadFile(path); err == nil {
		sc := bufio.NewScanner(bytes.NewReader(b))
		sc.Buffer(make([]byte, 1<<20), 16<<20)
		for sc.Scan() {
			var r StateRow
			if json.Unmarshal(sc.Bytes(), &r) == nil && r.Key != "" {
				s.done[r.Key] = r
			}
		}
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return nil, err
	}
	s.f = f
	return s, nil
}

// Get returns the last row for key.
func (s *StateFile) Get(key string) (StateRow, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	r, ok := s.done[key]
	return r, ok
}

// Record appends a row.
func (s *StateFile) Record(r StateRow) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.done[r.Key] = r
	if s.f != nil {
		b, _ := json.Marshal(r)
		_, _ = s.f.Write(append(b, '\n'))
	}
}

// Close closes the file.
func (s *StateFile) Close() error {
	if s.f != nil {
		return s.f.Close()
	}
	return nil
}

// Report summarizes a load.
type Report struct {
	Units          int            `json:"units"`
	OK             int64          `json:"ok"`
	Failed         int64          `json:"failed"`
	Skipped        int64          `json:"skipped"`
	Reextracted    int64          `json:"reextracted"`
	Degraded       int64          `json:"degraded"`
	LLMCalls       int64          `json:"llm_calls"`
	EmbeddingCalls int64          `json:"embedding_calls"`
	Tokens         int64          `json:"tokens"`
	RateLimited    int64          `json:"rate_limited"`
	Repaired       map[string]any `json:"repaired"`
	WallS          float64        `json:"wall_s"`
	EpisodesPerMin float64        `json:"episodes_per_min"`
	Failures       []StateRow     `json:"failures"`
}

// Options configure a load.
type Options struct {
	UsersParallel int
	KeepOrder     bool
	ProgressEvery int
	CallerMaxTier trust.Tier
	// Repair fills missing embeddings for a tenant at the end (nil = skip).
	Repair func(ctx context.Context, tenantID string) (map[string]int, error)
}

func asInt(v any) int64 {
	switch x := v.(type) {
	case int:
		return int64(x)
	case float64:
		return int64(x)
	}
	return 0
}

// Load ingests records with one goroutine per user (bounded by UsersParallel).
func Load(ctx context.Context, p *ingest.Pipeline, records []Record, state *StateFile, o Options) (*Report, error) {
	if o.CallerMaxTier == 0 {
		o.CallerMaxTier = trust.VerifiedUser
	}
	work, err := Expand(records, o.KeepOrder, o.CallerMaxTier)
	if err != nil {
		return nil, err
	}
	rep := &Report{Repaired: map[string]any{}, Failures: []StateRow{}}
	for _, u := range work {
		rep.Units += len(u)
	}
	started := time.Now()
	var finished atomic.Int64
	var failMu sync.Mutex

	account := func(res *ingest.Result) {
		atomic.AddInt64(&rep.LLMCalls, asInt(res.Metrics["llm_calls"]))
		atomic.AddInt64(&rep.EmbeddingCalls, asInt(res.Metrics["embedding_calls"]))
		atomic.AddInt64(&rep.Tokens, asInt(res.Metrics["total_tokens"]))
		if len(res.Degraded) > 0 {
			atomic.AddInt64(&rep.Degraded, 1)
		}
	}
	runUser := func(units []Unit) {
		for _, u := range units {
			if ctx.Err() != nil {
				return
			}
			prior, seen := state.Get(u.Key)
			if seen && prior.Status == "ok" {
				atomic.AddInt64(&rep.Skipped, 1)
				continue
			}
			var res *ingest.Result
			var err error
			if seen && prior.EpisodeID != "" {
				res, err = p.Reextract(ctx, u.Req.TenantID, u.Req.UserID, prior.EpisodeID)
				if err == nil && (res.Extraction == "ok" || res.Extraction == "already_extracted") {
					atomic.AddInt64(&rep.Reextracted, 1)
				}
			} else {
				res, err = p.Ingest(ctx, u.Req)
			}
			row := StateRow{Key: u.Key, Status: "failed"}
			if err != nil {
				row.Error = truncate(err.Error(), 300)
				if seen {
					row.EpisodeID = prior.EpisodeID
				}
			} else {
				account(res)
				row.EpisodeID, row.Error, row.Degraded, row.Metrics = res.EpisodeID, res.Error, res.Degraded, res.Metrics
				if res.Extraction == "ok" || res.Extraction == "already_extracted" {
					row.Status = "ok"
					if !(seen && prior.EpisodeID != "") {
						atomic.AddInt64(&rep.OK, 1)
					}
				}
			}
			state.Record(row)
			if row.Status == "failed" {
				atomic.AddInt64(&rep.Failed, 1)
				failMu.Lock()
				rep.Failures = append(rep.Failures, StateRow{Key: row.Key, Error: row.Error})
				failMu.Unlock()
			}
			if n := finished.Add(1); o.ProgressEvery > 0 && n%int64(o.ProgressEvery) == 0 {
				rate := 60 * float64(n) / time.Since(started).Seconds()
				slog.Warn("loaded units", "done", n+atomic.LoadInt64(&rep.Skipped), "of", rep.Units,
					"per_min", math.Round(rate*10)/10, "failed", atomic.LoadInt64(&rep.Failed))
			}
		}
	}

	eg := errgroup.Group{}
	eg.SetLimit(max(1, o.UsersParallel))
	keys := make([]UserKey, 0, len(work))
	for k := range work {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].TenantID != keys[j].TenantID {
			return keys[i].TenantID < keys[j].TenantID
		}
		return keys[i].UserID < keys[j].UserID
	})
	for _, k := range keys {
		units := work[k]
		eg.Go(func() error { runUser(units); return nil })
	}
	_ = eg.Wait()

	if rep.Degraded > 0 && o.Repair != nil {
		tenants := map[string]bool{}
		for _, k := range keys {
			tenants[k.TenantID] = true
		}
		for t := range tenants {
			done, err := o.Repair(ctx, t)
			if err != nil {
				slog.Warn("embedding repair failed", "tenant", t, "err", err)
			}
			rep.Repaired[t] = done
		}
	}
	if rl, ok := p.LLM.(interface{ RateLimited() int64 }); ok && p.LLM != nil {
		rep.RateLimited = rl.RateLimited()
	}
	rep.WallS = math.Round(time.Since(started).Seconds()*10) / 10
	if rep.WallS > 0 {
		rep.EpisodesPerMin = math.Round(600*float64(rep.OK+rep.Reextracted)/rep.WallS) / 10
	}
	if len(rep.Failures) > 20 {
		rep.Failures = rep.Failures[:20]
	}
	return rep, ctx.Err()
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n])
}
