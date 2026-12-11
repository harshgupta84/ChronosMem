// Package retrieval is hybrid fact + raw-evidence retrieval (Plan.md 6.3).
//
//  1. Query analysis (deterministic): temporal intent + mandatory ACL scope
//  2. Retrievers A (fact vector+FTS), B (graph expansion, depth <= 2), C (raw episodes)
//  3. Trust-weighted Reciprocal Rank Fusion
//  4. Low-confidence raw-evidence fallback
//  5. Structured response + token-budgeted context block (trust-labelled)
//
// Concurrency: the Python service ran every retriever sequentially on one session. Here the
// independent retrievers run as goroutines on separate pool connections: the query
// embedding, both FTS retrievers, hub lookup and entity matching start together; the two
// vector retrievers start as soon as the embedding arrives; only graph expansion (which
// needs the top fact hits as anchors) waits for phase one.
//
// Query-time embeddings are best-effort: with no embedder the engine degrades to
// full-text + graph retrieval instead of failing.
package retrieval

import (
	"context"
	"log/slog"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/jackc/pgx/v5/pgxpool"
	"golang.org/x/sync/errgroup"

	"github.com/harshgupta84/chronosmem/internal/db"
	"github.com/harshgupta84/chronosmem/internal/llm"
	"github.com/harshgupta84/chronosmem/internal/temporal"
	"github.com/harshgupta84/chronosmem/internal/trust"
)

const (
	RRFK               = 60
	CandidatesPerList  = 30
	GraphMaxDepth      = 2
	MinVectorSim       = 0.5  // absolute cosine floor for vector candidates
	LowConfidenceSim   = 0.65 // best fact similarity below this triggers raw fallback
	FallbackEpisodes   = 3
	SnippetChars       = 300
	maxMentionsMatched = 8
	maxAnchors         = 12
)

// Weights per ranked list in the fusion sum (Plan.md 6.3 step 3).
var Weights = map[string]float64{"fact_vec": 1.0, "fact_fts": 0.8, "graph": 0.5, "ep_vec": 0.7, "ep_fts": 0.5}

var listOrder = []string{"fact_vec", "fact_fts", "graph", "ep_vec", "ep_fts"}

// TierLabel is shown to the reader LLM next to every line of the context block.
var TierLabel = map[int]string{
	int(trust.UntrustedExternal): "UNTRUSTED EXTERNAL",
	int(trust.AgentInferred):     "AGENT INFERRED",
	int(trust.VerifiedSystem):    "VERIFIED SYSTEM",
	int(trust.VerifiedUser):      "TRUSTED USER",
	int(trust.SystemPolicy):      "SYSTEM POLICY",
}

// ---------------------------------------------------------------------------------------
// 1. Query analysis
// ---------------------------------------------------------------------------------------

var (
	monthNames = []string{"january", "february", "march", "april", "may", "june", "july",
		"august", "september", "october", "november", "december"}
	monthYearRx = regexp.MustCompile(`(?i)\b(?:in|during|around|of)\s+(` + strings.Join(monthNames, "|") + `)\s+(\d{4})\b`)
	yearRx      = regexp.MustCompile(`(?i)\b(?:in|during|around|of)\s+(\d{4})\b`)
	mentionRx   = regexp.MustCompile(`[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,3}`)
	phrasingRx  = regexp.MustCompile(`(?i)"|\b(exact(ly)?|verbatim|word for word|wording|what did (i|he|she|they|we) (say|write|tell)|quote|said|wrote)\b`)
	wordRx      = regexp.MustCompile(`[A-Za-z0-9]+`)
	longWordRx  = regexp.MustCompile(`[A-Za-z]{3,}`)
	stopWords   = func() map[string]bool {
		m := map[string]bool{}
		for _, w := range strings.Fields("what where when who how does did the and for are was were has have you your " +
			"with from that this about know live lives") {
			m[w] = true
		}
		return m
	}()
)

// DetectValidWindow finds explicit temporal intent ("in March 2025", "in 2024").
func DetectValidWindow(q string) *[2]time.Time {
	if m := monthYearRx.FindStringSubmatch(q); m != nil {
		month := 0
		for i, n := range monthNames {
			if strings.EqualFold(n, m[1]) {
				month = i + 1
			}
		}
		y, _ := strconv.Atoi(m[2])
		start := time.Date(y, time.Month(month), 1, 0, 0, 0, 0, time.UTC)
		end := start.AddDate(0, 1, 0).Add(-time.Microsecond)
		return &[2]time.Time{start, end}
	}
	if m := yearRx.FindStringSubmatch(q); m != nil {
		y, _ := strconv.Atoi(m[1])
		if y >= 1900 && y <= 2200 {
			return &[2]time.Time{time.Date(y, 1, 1, 0, 0, 0, 0, time.UTC),
				time.Date(y, 12, 31, 23, 59, 59, 999999000, time.UTC)}
		}
	}
	return nil
}

// Request is a search request. The ACL fields come from the authenticated caller.
type Request struct {
	TenantID           string
	UserID             string
	AgentID            string
	Query              string
	AsOfValid          *time.Time // "what was true then"
	AsOfBelief         *time.Time // "what did the system believe then"
	MinTrustTier       int
	TokenBudget        int
	IncludeRawFallback bool
	Limit              int
}

// Result is a search response.
type Result struct {
	ContextBlock string         `json:"context_block"`
	Facts        []db.Fact      `json:"facts"`
	Episodes     []db.Episode   `json:"episodes"`
	Diagnostics  map[string]any `json:"diagnostics"`
}

// Analyze builds the mandatory scope and the temporal window.
func Analyze(req Request, now time.Time) (db.Scope, db.Temporal, string) {
	scope := db.Scope{TenantID: req.TenantID, UserID: req.UserID, AgentID: req.AgentID, MinTrustTier: req.MinTrustTier}
	t := db.Temporal{Now: now}
	if req.AsOfValid != nil {
		t.Valid = &[2]time.Time{*req.AsOfValid, *req.AsOfValid} // facts valid at that instant
	} else {
		t.Valid = DetectValidWindow(req.Query)
	}
	t.Belief = req.AsOfBelief
	mode := "current"
	switch {
	case t.Valid != nil && t.Belief != nil:
		mode = "valid+belief"
	case t.Valid != nil:
		mode = "valid"
	case t.Belief != nil:
		mode = "belief"
	}
	return scope, t, mode
}

// ---------------------------------------------------------------------------------------
// 3. Trust-weighted RRF
// ---------------------------------------------------------------------------------------

// Key identifies a document across lists.
type Key struct{ Kind, ID string }

// RRF: score(d) = w_trust(d) * sum_r w_r / (k + rank_r(d)). Returns scores and keys in
// first-seen order (ties keep that order when sorted stably).
func RRF(lists map[string][]Key, tiers map[Key]int, k int) (map[Key]float64, []Key) {
	scores := map[Key]float64{}
	var order []Key
	for _, name := range listOrder {
		w := Weights[name]
		for rank, key := range lists[name] {
			if _, ok := scores[key]; !ok {
				order = append(order, key)
			}
			scores[key] += w / float64(k+rank+1)
		}
	}
	for key := range scores {
		scores[key] *= trust.Weight(tiers[key])
	}
	return scores, order
}

// ---------------------------------------------------------------------------------------
// Orchestration
// ---------------------------------------------------------------------------------------

// Engine runs searches.
type Engine struct {
	Pool *pgxpool.Pool
	LLM  llm.Embedder // nil: FTS + graph only
	// Parallelism bounds concurrent retriever queries per search (pool connections).
	Parallelism int
}

func round(f float64, places int) float64 {
	p := math.Pow(10, float64(places))
	return math.Round(f*p) / p
}

func ownNameTerms(userID string) map[string]bool {
	m := map[string]bool{}
	for _, t := range wordRx.FindAllString(userID, -1) {
		m[strings.ToLower(t)] = true
	}
	return m
}

func filterSim[T any](xs []T, sim func(T) *float64) []T {
	out := xs[:0:0]
	for _, x := range xs {
		if s := sim(x); s != nil && *s >= MinVectorSim {
			out = append(out, x)
		}
	}
	return out
}

// Search runs the whole retrieval pipeline.
func (e *Engine) Search(ctx context.Context, req Request, now time.Time) (*Result, error) {
	if now.IsZero() {
		now = time.Now().UTC()
	}
	if req.Limit <= 0 {
		req.Limit = 10
	}
	if req.TokenBudget <= 0 {
		req.TokenBudget = 1000
	}
	scope, tw, mode := Analyze(req, now)
	diag := map[string]any{"mode": mode}
	own := ownNameTerms(req.UserID)
	tsq := db.TsOrQuery(req.Query, 20, own)
	n := CandidatesPerList

	mentionSet := map[string]bool{}
	for _, m := range mentionRx.FindAllString(req.Query, -1) {
		mentionSet[m] = true
	}
	for _, t := range longWordRx.FindAllString(req.Query, -1) {
		lt := strings.ToLower(t)
		if !stopWords[lt] && !own[lt] {
			mentionSet[t] = true
		}
	}
	mentions := make([]string, 0, len(mentionSet))
	for m := range mentionSet {
		mentions = append(mentions, m)
	}
	sort.Strings(mentions)
	if len(mentions) > maxMentionsMatched {
		mentions = mentions[:maxMentionsMatched]
	}

	// ---- Phase 1: independent retrievers in parallel ---- //
	var (
		emb                    []float32
		factVec, factFTS       []db.Fact
		epVec, epFTS           []db.Episode
		hubs, matched          []string
	)
	eg, gctx := errgroup.WithContext(ctx)
	eg.SetLimit(max(2, e.Parallelism))
	if e.LLM != nil {
		eg.Go(func() error {
			v, err := e.LLM.EmbedQuery(gctx, req.Query)
			if err != nil { // degrade to FTS + graph
				slog.Warn("query embedding failed", "err", err)
				return nil
			}
			emb = v
			// The vector retrievers depend only on the embedding: run both at once.
			inner, ictx := errgroup.WithContext(gctx)
			inner.Go(func() (err error) { factVec, err = db.FactsByVector(ictx, e.Pool, scope, tw, v, n); return })
			inner.Go(func() (err error) { epVec, err = db.EpisodesByVector(ictx, e.Pool, scope, tw, v, n); return })
			return inner.Wait()
		})
	}
	eg.Go(func() (err error) { factFTS, err = db.FactsByFTS(gctx, e.Pool, scope, tw, tsq, n); return })
	eg.Go(func() (err error) { epFTS, err = db.EpisodesByFTS(gctx, e.Pool, scope, tw, tsq, n); return })
	eg.Go(func() (err error) { hubs, err = db.HubEntityIDs(gctx, e.Pool, scope); return })
	eg.Go(func() (err error) { matched, err = db.MatchEntities(gctx, e.Pool, scope, mentions, 3); return })
	if err := eg.Wait(); err != nil {
		return nil, err
	}
	diag["vector_used"] = emb != nil
	factVec = filterSim(factVec, func(f db.Fact) *float64 { return f.Sim })
	epVec = filterSim(epVec, func(e db.Episode) *float64 { return e.Sim })

	// ---- Phase 2: graph expansion from query entities + entities of the top fact hits ---- //
	hubSet := map[string]bool{}
	for _, h := range hubs {
		hubSet[h] = true
	}
	cand := append([]string{}, matched...)
	for _, f := range append(head(factVec, 5), head(factFTS, 5)...) {
		cand = append(cand, f.SubjectEntityID)
		if f.ObjectEntityID != nil {
			cand = append(cand, *f.ObjectEntityID)
		}
	}
	var anchors []string
	for _, a := range db.Dedupe(cand) {
		if a != "" && !hubSet[a] && len(anchors) < maxAnchors {
			anchors = append(anchors, a)
		}
	}
	graph, err := db.GraphExpand(ctx, e.Pool, scope, tw, anchors, GraphMaxDepth, n, hubs)
	if err != nil {
		return nil, err
	}

	// ---- Fusion ---- //
	facts := map[string]db.Fact{}
	for _, list := range [][]db.Fact{factVec, factFTS, graph} {
		for _, f := range list {
			if _, ok := facts[f.ID]; !ok {
				facts[f.ID] = f
			}
		}
	}
	eps := map[string]db.Episode{}
	for _, list := range [][]db.Episode{epVec, epFTS} {
		for _, ep := range list {
			if _, ok := eps[ep.ID]; !ok {
				eps[ep.ID] = ep
			}
		}
	}
	factKeys := func(fs []db.Fact) []Key {
		out := make([]Key, len(fs))
		for i, f := range fs {
			out[i] = Key{"fact", f.ID}
		}
		return out
	}
	epKeys := func(es []db.Episode) []Key {
		out := make([]Key, len(es))
		for i, ep := range es {
			out[i] = Key{"episode", ep.ID}
		}
		return out
	}
	lists := map[string][]Key{
		"fact_vec": factKeys(factVec), "fact_fts": factKeys(factFTS), "graph": factKeys(graph),
		"ep_vec": epKeys(epVec), "ep_fts": epKeys(epFTS),
	}
	tiers := map[Key]int{}
	for id, f := range facts {
		tiers[Key{"fact", id}] = f.TrustTier
	}
	for id, ep := range eps {
		tiers[Key{"episode", id}] = ep.TrustTier
	}
	scores, ranked := RRF(lists, tiers, RRFK)
	sort.SliceStable(ranked, func(i, j int) bool { return scores[ranked[i]] > scores[ranked[j]] })

	// ---- 4. Low-confidence raw-evidence fallback ---- //
	var bestSim *float64
	for _, f := range factVec {
		if bestSim == nil || *f.Sim > *bestSim {
			bestSim = f.Sim
		}
	}
	hasFactHit := len(factVec) > 0 || len(factFTS) > 0
	lowConf := !hasFactHit || (bestSim != nil && *bestSim < LowConfidenceSim)
	if bestSim != nil {
		diag["best_fact_similarity"] = round(*bestSim, 3)
	} else {
		diag["best_fact_similarity"] = nil
	}
	hits := map[string]int{}
	for k, v := range lists {
		hits[k] = len(v)
	}
	diag["low_confidence"] = lowConf
	diag["retriever_hits"] = hits
	diag["anchors"] = len(anchors)

	// Raw episodes are evidence, not the default answer: surfaced only when the structured
	// facts are low-confidence or the query asks for exact phrasing/details.
	phrasing := phrasingRx.MatchString(req.Query)
	wantRaw := req.IncludeRawFallback && (lowConf || phrasing)
	diag["phrasing_intent"] = phrasing
	var top []Key
	for _, k := range ranked {
		if k.Kind == "fact" && len(top) < req.Limit {
			top = append(top, k)
		}
	}
	if wantRaw {
		added := 0
		for _, k := range ranked {
			if k.Kind == "episode" && added < FallbackEpisodes {
				top = append(top, k)
				added++
			}
		}
		sort.SliceStable(top, func(i, j int) bool { return scores[top[i]] > scores[top[j]] })
	}

	res := &Result{Facts: []db.Fact{}, Episodes: []db.Episode{}, Diagnostics: diag}
	var factIDs []string
	for _, k := range top {
		s := round(scores[k], 6)
		if k.Kind == "fact" {
			f := facts[k.ID]
			f.Score = &s
			// valid_to written by a LATER supersession was not yet known at the belief instant.
			if tw.Belief != nil && f.SupersededAt != nil && f.SupersededAt.After(*tw.Belief) {
				f.ValidTo = nil
			}
			res.Facts = append(res.Facts, f)
			factIDs = append(factIDs, f.ID)
		} else {
			ep := eps[k.ID]
			ep.Score = &s
			res.Episodes = append(res.Episodes, ep)
		}
	}
	prov, err := db.ProvenanceFor(ctx, e.Pool, factIDs)
	if err != nil {
		return nil, err
	}
	for i := range res.Facts {
		res.Facts[i].Provenance = prov[res.Facts[i].ID]
		if res.Facts[i].Provenance == nil {
			res.Facts[i].Provenance = []db.Provenance{}
		}
	}
	diag["raw_fallback_used"] = wantRaw && len(res.Episodes) > 0
	res.ContextBlock = BuildContextBlock(res.Facts, res.Episodes, top, req.TokenBudget)
	return res, nil
}

func head[T any](xs []T, n int) []T {
	if len(xs) > n {
		return xs[:n]
	}
	return xs
}

// ---------------------------------------------------------------------------------------
// 5. Context block
// ---------------------------------------------------------------------------------------

func fmtDate(t *time.Time) string {
	if t == nil {
		return "present"
	}
	if !t.After(temporal.UnknownStart) {
		return "unknown"
	}
	return t.UTC().Format("2006-01-02")
}

func estTokens(s string) int { return max(1, utf8.RuneCountInString(s)/4) }

// BuildContextBlock renders trust-labelled lines in ranked order within the token budget.
func BuildContextBlock(facts []db.Fact, episodes []db.Episode, order []Key, budget int) string {
	fm := map[string]db.Fact{}
	for _, f := range facts {
		fm[f.ID] = f
	}
	em := map[string]db.Episode{}
	for _, ep := range episodes {
		em[ep.ID] = ep
	}
	var lines []string
	used := 0
	for _, k := range order {
		var line string
		if k.Kind == "fact" {
			f, ok := fm[k.ID]
			if !ok {
				continue
			}
			label := tierLabel(f.TrustTier)
			vf := f.ValidFrom
			line = "[" + label + "] " + f.FactText + " (valid " + fmtDate(&vf) + " -> " + fmtDate(f.ValidTo) + ")"
		} else {
			ep, ok := em[k.ID]
			if !ok {
				continue
			}
			snippet := strings.Join(strings.Fields(ep.RawContent), " ")
			if r := []rune(snippet); len(r) > SnippetChars {
				snippet = string(r[:SnippetChars])
			}
			oa := ep.OccurredAt
			line = "[RAW EVIDENCE, " + tierLabel(ep.TrustTier) + ", unverified quote] \"" + snippet +
				"\" (occurred " + fmtDate(&oa) + ")"
		}
		cost := estTokens(line)
		if used+cost > budget {
			break
		}
		lines = append(lines, line)
		used += cost
	}
	return strings.Join(lines, "\n")
}

func tierLabel(t int) string {
	if l, ok := TierLabel[t]; ok {
		return l
	}
	return "UNKNOWN"
}
