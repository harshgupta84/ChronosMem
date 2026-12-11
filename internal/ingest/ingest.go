// Package ingest is the hot-path write pipeline (Plan.md section 6.2).
//
//  1. Persist raw episode + embedding immediately (non-lossy; survives LLM failure)
//  2. Candidate conflict lookup, zero LLM calls: pg_trgm entity match + pgvector top-15
//  3. ONE structured LLM call (episode + occurred_at + candidates -> operations)
//  4. Deterministic validation (trust gate, section 6.1) and atomic commit of
//     ADD / SUPERSEDE / CORROBORATE + provenance + audit rows in a single transaction
//
// Pre-write: the trust tier comes from caller metadata only; tier <= 20 text is
// injection-scanned and flagged spans are stripped before the LLM sees it.
//
// Concurrency: independent I/O runs in goroutines (episode + query embeddings; the three
// candidate reads; a session's chunk embeddings are computed ahead of the sequential
// extract/commit loop). Write decisions stay serialized per user by db.LockUser.
package ingest

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"golang.org/x/sync/errgroup"

	"github.com/harshgupta84/chronosmem/internal/db"
	"github.com/harshgupta84/chronosmem/internal/llm"
	"github.com/harshgupta84/chronosmem/internal/predicates"
	"github.com/harshgupta84/chronosmem/internal/prompts"
	"github.com/harshgupta84/chronosmem/internal/session"
	"github.com/harshgupta84/chronosmem/internal/temporal"
	"github.com/harshgupta84/chronosmem/internal/trust"
)

const (
	visible = "(visibility IN ('shared_user', 'shared_org') OR agent_id = @agent_id)"
	topK    = 15
)

// Request is one episode to ingest.
type Request struct {
	TenantID      string
	UserID        string
	AgentID       string
	SourceType    string
	RawContent    string
	OccurredAt    time.Time // anchor for all relative dates
	Visibility    string
	SourceURI     string
	RequestedTier *int
	CallerMaxTier trust.Tier // from the authenticated credential, never the request body
	// Text shown to the extractor for resolving references only (e.g. the tail of the
	// previous chunk of a long session). Never extracted from; never stored.
	Context string
}

// OpOutcome is what happened to one proposed operation.
type OpOutcome struct {
	Action   string  `json:"action"` // ADD | SUPERSEDE | CORROBORATE | NOOP | BLOCKED_TRUST | BLOCKED_INJECTION
	FactText string  `json:"fact_text"`
	FactID   *string `json:"fact_id"`
	Reason   string  `json:"reason"`
}

// Result of ingesting one episode.
type Result struct {
	EpisodeID      string
	TrustTier      int
	InjectionFlags int
	Extraction     string // ok | skipped_no_llm | failed | already_extracted
	Error          string
	// Best-effort steps that failed (episode_embedding, fact_embeddings): the data is stored
	// but not vector-searchable until the repair job fills the gaps.
	Degraded []string
	Outcomes []OpOutcome
	Metrics  map[string]any
}

// Committed reports whether any fact row changed.
func (r *Result) Committed() bool {
	for _, o := range r.Outcomes {
		switch o.Action {
		case "ADD", "SUPERSEDE", "CORROBORATE":
			return true
		}
	}
	return false
}

// Hook runs after each episode (e.g. to enqueue cold-path jobs). Errors are logged only.
type Hook func(ctx context.Context, req Request, res *Result)

// Pipeline runs the hot path.
type Pipeline struct {
	Pool  *pgxpool.Pool
	LLM   llm.Client // nil: extraction unavailable, raw episodes are still stored
	After Hook
	// ChunkEmbedConcurrency bounds how many session chunks are embedded ahead.
	ChunkEmbedConcurrency int
}

var systemPrompt = sync.OnceValue(func() string {
	return prompts.Load("extraction_system") + predicates.SeedPrompt() + "\n"
})

// SystemPrompt is the extraction rules + the static seed predicate vocabulary.
func SystemPrompt() string { return systemPrompt() }

type candidate struct {
	ID        string    `json:"id"`
	Predicate string    `json:"predicate"`
	ValidFrom time.Time `json:"-"`
	FactText  string    `json:"fact_text"`
}

// BuildUserPrompt renders the per-episode prompt.
func BuildUserPrompt(text string, occurredAt time.Time, speaker string, cands []candidate,
	userPreds []predicates.UserPredicate, contextText string) string {
	// Rendered exactly like Python's json.dumps (", " / ": " separators, ASCII-only), so the
	// prompt is byte-identical to the Python service's.
	var b strings.Builder
	b.WriteByte('[')
	for i, c := range cands {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString(`{"id": ` + pyString(c.ID) + `, "predicate": ` + pyString(c.Predicate) +
			`, "valid_from": ` + pyString(temporal.IsoFormat(c.ValidFrom.UTC())) +
			`, "fact_text": ` + pyString(c.FactText) + `}`)
	}
	b.WriteByte(']')
	prev := strings.TrimSpace(contextText)
	if prev == "" {
		prev = "(none)"
	}
	return prompts.Render("extraction_user", map[string]string{
		"occurred_at":      temporal.IsoFormat(occurredAt),
		"speaker":          speaker,
		"existing_facts":   b.String(),
		"episode":          text,
		"user_predicates":  predicates.UserVocabulary(userPreds, 40),
		"previous_context": prev,
	})
}

// pyString encodes s like Python's json.dumps(ensure_ascii=True).
func pyString(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		default:
			switch {
			case r < 0x20 || (r > 0x7f && r <= 0xffff):
				fmt.Fprintf(&b, `\u%04x`, r)
			case r > 0xffff:
				r -= 0x10000
				fmt.Fprintf(&b, `\u%04x\u%04x`, 0xd800+(r>>10), 0xdc00+(r&0x3ff))
			default:
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
	return b.String()
}

// ---------------------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------------------

type timings map[string]float64

func (t timings) time(stage string, fn func()) {
	start := time.Now()
	fn()
	t[stage+"_ms"] = msSince(start)
}

func msSince(t time.Time) float64 {
	return math.Round(float64(time.Since(t).Microseconds())/100) / 10
}

// vectors precomputed for an episode (session chunks are embedded ahead).
type vectors struct {
	episode, query []float32
	done           bool
}

// Ingest runs the hot path for one episode and attaches write-cost metrics.
func (p *Pipeline) Ingest(ctx context.Context, req Request) (*Result, error) {
	return p.ingest(ctx, req, nil, nil)
}

func (p *Pipeline) ingest(ctx context.Context, req Request, pre *vectors, meter *llm.Meter) (*Result, error) {
	if meter == nil {
		meter = &llm.Meter{}
	}
	ctx = llm.WithMeter(ctx, meter)
	start := time.Now()
	tm := timings{}
	res, err := p.run(ctx, req, pre, tm)
	if err != nil {
		return nil, err
	}
	p.finish(ctx, req, res, start, tm, meter)
	return res, nil
}

func (p *Pipeline) finish(ctx context.Context, req Request, res *Result, start time.Time, tm timings, meter *llm.Meter) {
	m := map[string]any{"total_ms": msSince(start)}
	for k, v := range tm {
		m[k] = v
	}
	for k, v := range meter.Summary() {
		m[k] = v
	}
	m["operations"] = len(res.Outcomes)
	res.Metrics = m
	slog.Info("ingest", "episode_id", res.EpisodeID, "extraction", res.Extraction,
		"total_ms", m["total_ms"], "operations", len(res.Outcomes))
	if p.After != nil {
		p.After(context.WithoutCancel(ctx), req, res)
	}
}

func (p *Pipeline) embedEpisode(ctx context.Context, raw, sanitized string) vectors {
	var v vectors
	v.done = true
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		if vs, err := p.LLM.EmbedDocuments(ctx, []string{raw}); err == nil && len(vs) == 1 {
			v.episode = vs[0]
		} else if err != nil {
			slog.Warn("episode embedding failed", "err", err)
		}
	}()
	go func() {
		defer wg.Done()
		if q, err := p.LLM.EmbedQuery(ctx, sanitized); err == nil {
			v.query = q
		} else {
			slog.Warn("query embedding failed", "err", err)
		}
	}()
	wg.Wait()
	return v
}

func (p *Pipeline) run(ctx context.Context, req Request, pre *vectors, tm timings) (*Result, error) {
	if req.OccurredAt.IsZero() {
		return nil, errors.New("occurred_at is required")
	}
	if req.Visibility == "" {
		req.Visibility = "shared_user"
	}
	tier, err := trust.ResolveTier(req.SourceType, req.RequestedTier, req.CallerMaxTier)
	if err != nil {
		return nil, err
	}
	scan := trust.ScanForInjection(req.RawContent, tier)
	contextText := ""
	if req.Context != "" {
		contextText = trust.ScanForInjection(req.Context, tier).SanitizedText
	}

	// Embeddings are best-effort: a provider outage must not block persistence. The stored
	// vector is a DOCUMENT embedding; candidate lookup needs a QUERY embedding.
	var vec vectors
	if p.LLM != nil {
		if pre != nil && pre.done {
			vec = *pre
		} else {
			tm.time("embed_episode", func() { vec = p.embedEpisode(ctx, req.RawContent, scan.SanitizedText) })
		}
	}
	var degraded []string
	if p.LLM != nil && vec.episode == nil {
		degraded = append(degraded, "episode_embedding")
	}

	// ---- Step 1: persist raw episode (+ injection audit) in its own txn ---- //
	var episodeID string
	tm.time("persist", func() {
		err = pgx.BeginFunc(ctx, p.Pool, func(tx pgx.Tx) error {
			if err := tx.QueryRow(ctx, `INSERT INTO episodes (tenant_id, user_id, agent_id,
				visibility, source_type, source_uri, trust_tier, raw_content, embedding, occurred_at)
				VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::vector, $10) RETURNING id::text`,
				req.TenantID, req.UserID, req.AgentID, req.Visibility, req.SourceType,
				db.Nullable(req.SourceURI), int(tier), req.RawContent, db.VecLiteral(vec.episode),
				req.OccurredAt).Scan(&episodeID); err != nil {
				return err
			}
			for _, s := range scan.Flagged {
				if err := db.Audit(ctx, tx, req.TenantID, req.UserID, req.AgentID,
					trust.BlockedInjection, "", episodeID, "injection pattern "+s.Pattern,
					map[string]any{"span": s.Text, "start": s.Start, "end": s.End}); err != nil {
					return err
				}
			}
			return nil
		})
	})
	if err != nil {
		return nil, fmt.Errorf("persist episode: %w", err)
	}

	res := &Result{EpisodeID: episodeID, TrustTier: int(tier), InjectionFlags: len(scan.Flagged),
		Extraction: "ok", Degraded: degraded}
	if p.LLM == nil {
		res.Extraction = "skipped_no_llm"
		return res, nil
	}
	return p.extractAndCommit(ctx, req, res, scan.SanitizedText, vec.query, contextText, tm)
}

// Reextract re-runs extraction (steps 2-4) for a stored episode whose extraction failed.
// The raw episode is NOT stored again. Idempotent: an episode that already backs any fact
// is left alone.
func (p *Pipeline) Reextract(ctx context.Context, tenantID, userID, episodeID string) (*Result, error) {
	if p.LLM == nil {
		return nil, errors.New("no LLM configured")
	}
	var req Request
	var tier int
	var sourceURI *string
	var done bool
	err := p.Pool.QueryRow(ctx, `SELECT e.agent_id, e.visibility, e.source_type, e.source_uri,
			e.trust_tier, e.raw_content, e.occurred_at,
			EXISTS (SELECT 1 FROM fact_provenance p WHERE p.episode_id = e.id)
		FROM episodes e WHERE e.id = $1::uuid AND e.tenant_id = $2 AND e.user_id = $3
		  AND e.deleted_at IS NULL`, episodeID, tenantID, userID).
		Scan(&req.AgentID, &req.Visibility, &req.SourceType, &sourceURI, &tier, &req.RawContent,
			&req.OccurredAt, &done)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, fmt.Errorf("episode %s not found: %w", episodeID, ErrNotFound)
	}
	if err != nil {
		return nil, err
	}
	req.TenantID, req.UserID = tenantID, userID
	if sourceURI != nil {
		req.SourceURI = *sourceURI
	}
	req.RequestedTier = &tier
	req.CallerMaxTier = trust.Tier(tier)
	if done {
		return &Result{EpisodeID: episodeID, TrustTier: tier, Extraction: "already_extracted"}, nil
	}
	meter := &llm.Meter{}
	ctx = llm.WithMeter(ctx, meter)
	start, tm := time.Now(), timings{}
	// Injection spans were audited when the episode was stored; only re-sanitize here.
	sanitized := trust.ScanForInjection(req.RawContent, trust.Tier(tier)).SanitizedText
	q, err := p.LLM.EmbedQuery(ctx, sanitized)
	if err != nil {
		slog.Warn("query embedding failed", "err", err)
		q = nil
	}
	res := &Result{EpisodeID: episodeID, TrustTier: tier, Extraction: "ok"}
	res, err = p.extractAndCommit(ctx, req, res, sanitized, q, "", tm)
	if err != nil {
		return nil, err
	}
	p.finish(ctx, req, res, start, tm, meter)
	return res, nil
}

// ErrNotFound marks a missing episode.
var ErrNotFound = errors.New("not found")

func (p *Pipeline) extractAndCommit(ctx context.Context, req Request, res *Result, sanitized string,
	queryVec []float32, contextText string, tm timings) (*Result, error) {
	// ---- Step 2: candidate conflicts (zero LLM calls; independent reads in parallel) ---- //
	var cands []candidate
	var userPreds []predicates.UserPredicate
	var err error
	tm.time("candidates", func() {
		eg, gctx := errgroup.WithContext(ctx)
		eg.Go(func() (e error) { cands, e = p.candidates(gctx, req, sanitized, queryVec); return })
		eg.Go(func() (e error) { userPreds, e = p.userPredicates(gctx, req); return })
		err = eg.Wait()
	})
	if err != nil {
		return nil, fmt.Errorf("candidate lookup: %w", err)
	}

	// ---- Step 3: single structured LLM call ---- //
	var out ExtractionOutput
	tm.time("extract", func() {
		err = p.LLM.GenerateStructured(ctx,
			BuildUserPrompt(sanitized, req.OccurredAt, req.UserID, cands, userPreds, contextText),
			SystemPrompt(), ExtractionSchema, &out)
	})
	if err != nil { // the raw episode is already safe
		slog.Warn("extraction failed", "episode_id", res.EpisodeID, "err", err)
		res.Extraction = "failed"
		res.Error = truncateRunes(err.Error(), 300)
		return res, nil
	}
	ops := cleanOps(out.Operations, sanitized)
	if len(ops) == 0 {
		return res, nil
	}

	factVecs := make([][]float32, len(ops))
	tm.time("embed_facts", func() {
		texts := make([]string, len(ops))
		for i, o := range ops {
			texts[i] = o.FactText
		}
		if vs, e := p.LLM.EmbedDocuments(ctx, texts); e == nil && len(vs) == len(ops) {
			factVecs = vs
		} else {
			slog.Warn("fact embedding failed", "err", e)
			res.Degraded = append(res.Degraded, "fact_embeddings")
		}
	})

	// ---- Step 4: gate + atomic commit ---- //
	tm.time("commit", func() {
		var outcomes []OpOutcome
		err = pgx.BeginFunc(ctx, p.Pool, func(tx pgx.Tx) error {
			outcomes = outcomes[:0]
			// Serialize write decisions per user: every read below sees the state committed
			// by any concurrent ingest/unlearn for this user.
			if err := db.LockUser(ctx, tx, req.TenantID, req.UserID); err != nil {
				return err
			}
			for i, op := range ops {
				o, err := apply(ctx, tx, req, res.EpisodeID, trust.Tier(res.TrustTier), op, factVecs[i])
				if err != nil {
					return err
				}
				outcomes = append(outcomes, o)
			}
			return nil
		})
		res.Outcomes = outcomes
	})
	if err != nil {
		return nil, fmt.Errorf("commit: %w", err)
	}
	return res, nil
}

func truncateRunes(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n])
}

func cleanOps(operations []Operation, episodeText string) []Operation {
	var ops []Operation
	for _, op := range operations {
		op.normalize()
		if !validOps[op.Op] {
			slog.Warn("dropping operation with unknown op", "op", op.Op)
			continue
		}
		if op.Op == "NOOP" {
			continue
		}
		if op.Subject == nil || strings.TrimSpace(op.Subject.Name) == "" || op.Predicate == "" ||
			(op.ObjectEntity == nil && op.ObjectLiteral == "") {
			slog.Warn("dropping incomplete operation", "fact_text", op.FactText)
			continue
		}
		if strings.TrimSpace(op.FactText) == "" {
			// Some models omit the sentence but give the full triple: render it
			// deterministically rather than lose the fact.
			obj := op.ObjectLiteral
			if op.ObjectEntity != nil {
				obj = op.ObjectEntity.Name
			}
			verb := strings.ToLower(strings.ReplaceAll(op.Predicate, "_", " "))
			op.FactText = op.Subject.Name + " " + verb + " " + obj + "."
		}
		if op.QuoteSnippet != "" && !strings.Contains(episodeText, op.QuoteSnippet) {
			op.QuoteSnippet = "" // unverifiable quote
		}
		ops = append(ops, op)
	}
	return ops
}

// ---------------------------------------------------------------------------------------
// Step 2: candidate lookup
// ---------------------------------------------------------------------------------------

var mentionRx = regexp.MustCompile(`[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,3}`)

// Mentions are capitalized phrases (the deterministic entity-mention heuristic).
func Mentions(text string) []string {
	return db.Dedupe(mentionRx.FindAllString(text, -1))
}

func scanCandidates(rows pgx.Rows) ([]candidate, error) {
	return pgx.CollectRows(rows, func(r pgx.CollectableRow) (candidate, error) {
		var c candidate
		err := r.Scan(&c.ID, &c.Predicate, &c.FactText, &c.ValidFrom)
		return c, err
	})
}

func (p *Pipeline) candidates(ctx context.Context, req Request, text string, vec []float32) ([]candidate, error) {
	base := pgx.NamedArgs{"tenant_id": req.TenantID, "user_id": req.UserID, "agent_id": req.AgentID, "k": topK}
	const cols = "id::text, predicate, fact_text, valid_from"
	const active = "superseded_at IS NULL AND valid_to IS NULL"
	mentions := append(Mentions(text), req.UserID)

	var byEntity, byVector []candidate
	eg, gctx := errgroup.WithContext(ctx)
	eg.Go(func() error {
		args := pgx.NamedArgs{"ms": mentions}
		for k, v := range base {
			args[k] = v
		}
		rows, err := p.Pool.Query(gctx, `WITH ids AS (
				SELECT DISTINCT m.id FROM unnest(@ms::text[]) AS u(mention)
				CROSS JOIN LATERAL (SELECT id FROM entities
					WHERE tenant_id = @tenant_id AND user_id = @user_id
					  AND canonical_name % u.mention LIMIT 5) m)
			SELECT `+cols+` FROM facts
			WHERE tenant_id = @tenant_id AND user_id = @user_id AND `+visible+` AND `+active+`
			  AND (subject_entity_id IN (SELECT id FROM ids) OR object_entity_id IN (SELECT id FROM ids))
			ORDER BY valid_from DESC LIMIT @k`, args)
		if err != nil {
			return err
		}
		byEntity, err = scanCandidates(rows)
		return err
	})
	if vec != nil {
		eg.Go(func() error {
			args := pgx.NamedArgs{"emb": db.VecLiteral(vec)}
			for k, v := range base {
				args[k] = v
			}
			rows, err := p.Pool.Query(gctx, `SELECT `+cols+` FROM facts
				WHERE tenant_id = @tenant_id AND user_id = @user_id AND `+visible+`
				  AND `+active+` AND embedding IS NOT NULL
				ORDER BY embedding <=> CAST(@emb AS vector) LIMIT @k`, args)
			if err != nil {
				return err
			}
			byVector, err = scanCandidates(rows)
			return err
		})
	}
	if err := eg.Wait(); err != nil {
		return nil, err
	}
	// Entity matches first, then vector neighbours, deduplicated, at most topK.
	seen := map[string]bool{}
	var out []candidate
	for _, c := range append(byEntity, byVector...) {
		if !seen[c.ID] && len(out) < topK {
			seen[c.ID] = true
			out = append(out, c)
		}
	}
	return out, nil
}

// userPredicates: predicates already used for this user (most used first) with their
// registered cardinality.
func (p *Pipeline) userPredicates(ctx context.Context, req Request) ([]predicates.UserPredicate, error) {
	rows, err := p.Pool.Query(ctx, `SELECT predicate, (array_agg(cardinality ORDER BY ingested_at, id))[1]
		FROM facts WHERE tenant_id = @tenant_id AND user_id = @user_id AND `+visible+`
		GROUP BY predicate ORDER BY count(*) DESC, predicate LIMIT 60`,
		pgx.NamedArgs{"tenant_id": req.TenantID, "user_id": req.UserID, "agent_id": req.AgentID})
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(r pgx.CollectableRow) (predicates.UserPredicate, error) {
		var u predicates.UserPredicate
		err := r.Scan(&u.Name, &u.Cardinality)
		return u, err
	})
}

// ---------------------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------------------

// IngestSession ingests a long conversation as ordered chunks. Extraction and commit are
// strictly sequential (supersession depends on order), but every chunk's embeddings depend
// only on its own text, so they are computed concurrently ahead of the sequential loop.
func (p *Pipeline) IngestSession(ctx context.Context, base Request, turns []session.Turn, sessionDate time.Time) ([]*Result, error) {
	chunks := session.Plan(turns, sessionDate)
	pre := make([]*vectors, len(chunks))
	meters := make([]*llm.Meter, len(chunks))
	for i := range meters {
		meters[i] = &llm.Meter{}
	}
	ready := make([]chan struct{}, len(chunks))
	for i := range ready {
		ready[i] = make(chan struct{})
	}
	if p.LLM != nil {
		tier, err := trust.ResolveTier(base.SourceType, base.RequestedTier, base.CallerMaxTier)
		if err != nil {
			return nil, err
		}
		sem := make(chan struct{}, max(1, p.ChunkEmbedConcurrency))
		for i, c := range chunks {
			go func() {
				defer close(ready[i])
				select {
				case sem <- struct{}{}:
				case <-ctx.Done():
					return
				}
				defer func() { <-sem }()
				sanitized := trust.ScanForInjection(c.Content, tier).SanitizedText
				v := p.embedEpisode(llm.WithMeter(ctx, meters[i]), c.Content, sanitized)
				pre[i] = &v
			}()
		}
	} else {
		for i := range ready {
			close(ready[i])
		}
	}

	results := make([]*Result, 0, len(chunks))
	for i, c := range chunks {
		select {
		case <-ready[i]:
		case <-ctx.Done():
			return results, ctx.Err()
		}
		req := base
		req.RawContent, req.OccurredAt, req.Context = c.Content, c.OccurredAt, c.Context
		res, err := p.ingest(ctx, req, pre[i], meters[i])
		if err != nil {
			return results, err
		}
		results = append(results, res)
	}
	return results, nil
}
