package db

import (
	"context"
	"regexp"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
)

// Parameterized read SQL for retrieval (Plan.md 6.3, section 9). Every query is built from
// Scope (mandatory ACL, invariant 12) and Temporal (bi-temporal window). Nothing here is
// reachable without both.

// Scope is the ACL context of a read.
type Scope struct {
	TenantID     string
	UserID       string
	AgentID      string
	MinTrustTier int
}

// Temporal is the bi-temporal window of a read.
//
// Now: wall clock of the query. Valid: [start, end] window in world time, or nil. Belief:
// transaction-time instant ("what did the system believe then"), or nil. Neither set ->
// current truth.
type Temporal struct {
	Now    time.Time
	Valid  *[2]time.Time
	Belief *time.Time
}

// Provenance links a fact to the episode that backs it.
type Provenance struct {
	EpisodeID string  `json:"episode_id"`
	Quote     *string `json:"quote"`
	CharStart *int    `json:"char_start"`
	CharEnd   *int    `json:"char_end"`
}

// Fact is a fact row as retrieval returns it.
type Fact struct {
	ID              string       `db:"id" json:"id"`
	FactText        string       `db:"fact_text" json:"fact_text"`
	Predicate       string       `db:"predicate" json:"predicate"`
	FactCategory    string       `db:"fact_category" json:"fact_category"`
	TrustTier       int          `db:"trust_tier" json:"trust_tier"`
	Confidence      float64      `db:"confidence" json:"confidence"`
	ValidFrom       time.Time    `db:"valid_from" json:"valid_from"`
	ValidTo         *time.Time   `db:"valid_to" json:"valid_to"`
	IngestedAt      time.Time    `db:"ingested_at" json:"ingested_at"`
	SupersededAt    *time.Time   `db:"superseded_at" json:"superseded_at"`
	SubjectEntityID string       `db:"subject_entity_id" json:"subject_entity_id"`
	ObjectEntityID  *string      `db:"object_entity_id" json:"object_entity_id"`
	SubjectName     string       `db:"subject_name" json:"subject_name"`
	ObjectName      *string      `db:"object_name" json:"object_name"`
	SupersededByID  *string      `db:"superseded_by_id" json:"superseded_by_id,omitempty"`
	Sim             *float64     `db:"sim" json:"sim,omitempty"`
	Rank            *float64     `db:"rank" json:"rank,omitempty"`
	Depth           *int         `db:"depth" json:"depth,omitempty"`
	Score           *float64     `db:"-" json:"score,omitempty"`
	State           string       `db:"-" json:"state,omitempty"`
	Provenance      []Provenance `db:"-" json:"provenance"`
}

// Episode is a raw episode row as retrieval returns it.
type Episode struct {
	ID         string    `db:"id" json:"id"`
	RawContent string    `db:"raw_content" json:"raw_content"`
	TrustTier  int       `db:"trust_tier" json:"trust_tier"`
	SourceType string    `db:"source_type" json:"source_type"`
	SourceURI  *string   `db:"source_uri" json:"source_uri"`
	OccurredAt time.Time `db:"occurred_at" json:"occurred_at"`
	IngestedAt time.Time `db:"ingested_at" json:"ingested_at"`
	Sim        *float64  `db:"sim" json:"sim,omitempty"`
	Rank       *float64  `db:"rank" json:"rank,omitempty"`
	Score      *float64  `db:"-" json:"score,omitempty"`
}

var tsTerm = regexp.MustCompile(`[A-Za-z0-9]+`)

// TsOrQuery turns a natural-language question into an OR-joined tsquery string (empty if
// no usable terms). exclude drops terms that match nearly every row (the user's own name).
func TsOrQuery(query string, maxTerms int, exclude map[string]bool) string {
	var terms []string
	for _, t := range tsTerm.FindAllString(query, -1) {
		lt := strings.ToLower(t)
		if len(t) > 1 && !exclude[lt] {
			terms = append(terms, lt)
		}
	}
	if len(terms) > maxTerms {
		terms = terms[:maxTerms]
	}
	seen := map[string]bool{}
	var out []string
	for _, t := range terms {
		if !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	return strings.Join(out, " | ")
}

func acl(a string) string {
	return a + ".tenant_id = @tenant_id AND " + a + ".user_id = @user_id AND (" + a +
		".visibility IN ('shared_user', 'shared_org') OR " + a + ".agent_id = @agent_id) AND " +
		a + ".trust_tier >= @min_tier"
}

func params(s Scope, t Temporal, extra pgx.NamedArgs) pgx.NamedArgs {
	p := pgx.NamedArgs{"tenant_id": s.TenantID, "user_id": s.UserID, "agent_id": s.AgentID,
		"min_tier": s.MinTrustTier, "now": t.Now}
	if t.Valid != nil {
		p["valid_start"], p["valid_end"] = t.Valid[0], t.Valid[1]
	}
	if t.Belief != nil {
		p["belief"] = *t.Belief
	}
	for k, v := range extra {
		p[k] = v
	}
	return p
}

// FactFilter is the ACL + bi-temporal predicate for facts.
//
//	current:     superseded_at IS NULL AND valid now (past EVENTS stay true)
//	valid-time:  valid interval overlaps the window
//	belief-time: recorded and not yet superseded at that instant
func FactFilter(a string, t Temporal) string {
	parts := []string{acl(a)}
	if t.Valid == nil && t.Belief == nil {
		parts = append(parts, a+".superseded_at IS NULL AND "+a+".valid_from <= @now AND ("+
			a+".valid_to IS NULL OR "+a+".valid_to > @now OR "+a+".fact_category = 'event')")
	}
	if t.Valid != nil {
		parts = append(parts, a+".valid_from <= @valid_end AND ("+a+".valid_to IS NULL OR "+
			a+".valid_to > @valid_start)")
	}
	if t.Belief != nil {
		parts = append(parts, a+".ingested_at <= @belief AND ("+a+".superseded_at IS NULL OR "+
			a+".superseded_at > @belief)")
	}
	return strings.Join(parts, " AND ")
}

// EpisodeFilter is the ACL + temporal predicate for raw episodes.
func EpisodeFilter(a string, t Temporal) string {
	parts := []string{acl(a), a + ".deleted_at IS NULL"}
	if t.Valid != nil {
		parts = append(parts, a+".occurred_at <= @valid_end")
	}
	if t.Belief != nil {
		parts = append(parts, a+".ingested_at <= @belief")
	}
	return strings.Join(parts, " AND ")
}

const (
	factCols = `f.id::text AS id, f.fact_text, f.predicate, f.fact_category, f.trust_tier,
    f.confidence, f.valid_from, f.valid_to, f.ingested_at, f.superseded_at,
    f.subject_entity_id::text AS subject_entity_id, f.object_entity_id::text AS object_entity_id,
    s.canonical_name AS subject_name, o.canonical_name AS object_name`
	factJoin = `FROM facts f JOIN entities s ON s.id = f.subject_entity_id
    LEFT JOIN entities o ON o.id = f.object_entity_id`
	epCols = `e.id::text AS id, e.raw_content, e.trust_tier, e.source_type, e.source_uri,
    e.occurred_at, e.ingested_at`
)

func facts(ctx context.Context, q Querier, sql string, args pgx.NamedArgs) ([]Fact, error) {
	rows, err := q.Query(ctx, sql, args)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, pgx.RowToStructByNameLax[Fact])
}

func episodes(ctx context.Context, q Querier, sql string, args pgx.NamedArgs) ([]Episode, error) {
	rows, err := q.Query(ctx, sql, args)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, pgx.RowToStructByNameLax[Episode])
}

// FactsByVector is retriever A (vector).
func FactsByVector(ctx context.Context, q Querier, s Scope, t Temporal, emb []float32, limit int) ([]Fact, error) {
	return facts(ctx, q, `SELECT `+factCols+`, 1 - (f.embedding <=> CAST(@emb AS vector)) AS sim
		`+factJoin+` WHERE `+FactFilter("f", t)+` AND f.embedding IS NOT NULL
		ORDER BY f.embedding <=> CAST(@emb AS vector) LIMIT @n`,
		params(s, t, pgx.NamedArgs{"emb": VecLiteral(emb), "n": limit}))
}

// FactsByFTS is retriever A (full text).
func FactsByFTS(ctx context.Context, q Querier, s Scope, t Temporal, tsq string, limit int) ([]Fact, error) {
	if tsq == "" {
		return nil, nil
	}
	return facts(ctx, q, `SELECT `+factCols+`, ts_rank_cd(f.fact_tsv, q)::float8 AS rank
		`+factJoin+`, to_tsquery('english', @tsq) q
		WHERE `+FactFilter("f", t)+` AND f.fact_tsv @@ q
		ORDER BY rank DESC LIMIT @n`,
		params(s, t, pgx.NamedArgs{"tsq": tsq, "n": limit}))
}

// MatchEntities finds entities whose names are trigram-similar to the mentions.
func MatchEntities(ctx context.Context, q Querier, s Scope, mentions []string, perMention int) ([]string, error) {
	if len(mentions) == 0 {
		return nil, nil
	}
	rows, err := q.Query(ctx, `SELECT m.id FROM unnest(@ms::text[]) WITH ORDINALITY AS u(mention, ord)
		CROSS JOIN LATERAL (
			SELECT id::text AS id, similarity(canonical_name, u.mention) AS sim FROM entities
			WHERE tenant_id = @tenant_id AND user_id = @user_id AND canonical_name % u.mention
			ORDER BY similarity(canonical_name, u.mention) DESC LIMIT @k) m
		ORDER BY u.ord, m.sim DESC`,
		pgx.NamedArgs{"tenant_id": s.TenantID, "user_id": s.UserID, "ms": mentions, "k": perMention})
	if err != nil {
		return nil, err
	}
	ids, err := pgx.CollectRows(rows, pgx.RowTo[string])
	return Dedupe(ids), err
}

// HubEntityIDs returns the user's own entity: it touches every fact, so graph walks must
// not pass through it.
func HubEntityIDs(ctx context.Context, q Querier, s Scope) ([]string, error) {
	rows, err := q.Query(ctx, `SELECT id::text FROM entities WHERE tenant_id = $1
		AND user_id = $2 AND lower(canonical_name) = lower($2)`, s.TenantID, s.UserID)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, pgx.RowTo[string])
}

// GraphExpand is retriever B: a bounded WITH RECURSIVE walk over entity edges. Returns
// facts touching any reached entity, nearest first. blocked entities are never entered.
func GraphExpand(ctx context.Context, q Querier, s Scope, t Temporal, anchors []string,
	maxDepth, limit int, blocked []string) ([]Fact, error) {
	if len(anchors) == 0 {
		return nil, nil
	}
	if blocked == nil {
		blocked = []string{}
	}
	return facts(ctx, q, `WITH RECURSIVE walk(entity_id, depth) AS (
			SELECT a, 0 FROM unnest(CAST(@anchors AS uuid[])) AS a
		  UNION
			SELECT CASE WHEN f.subject_entity_id = w.entity_id
			            THEN f.object_entity_id ELSE f.subject_entity_id END, w.depth + 1
			FROM walk w
			JOIN facts f ON f.subject_entity_id = w.entity_id
			             OR f.object_entity_id = w.entity_id
			WHERE w.depth < @max_depth AND `+FactFilter("f", t)+`
			  AND f.object_entity_id IS NOT NULL
			  AND (CASE WHEN f.subject_entity_id = w.entity_id
			            THEN f.object_entity_id ELSE f.subject_entity_id END)
			      <> ALL(CAST(@blocked AS uuid[]))
		),
		reached AS (SELECT entity_id, MIN(depth) AS depth FROM walk GROUP BY entity_id)
		SELECT * FROM (
		  SELECT DISTINCT ON (f.id) `+factCols+`, r.depth
		  `+factJoin+`
		  JOIN reached r ON r.entity_id = f.subject_entity_id
		                 OR r.entity_id = f.object_entity_id
		  WHERE `+FactFilter("f", t)+`
		  ORDER BY f.id, r.depth
		) x ORDER BY depth, valid_from DESC LIMIT @n`,
		params(s, t, pgx.NamedArgs{"anchors": anchors, "max_depth": maxDepth, "n": limit,
			"blocked": blocked}))
}

// EpisodesByVector is retriever C (vector).
func EpisodesByVector(ctx context.Context, q Querier, s Scope, t Temporal, emb []float32, limit int) ([]Episode, error) {
	return episodes(ctx, q, `SELECT `+epCols+`, 1 - (e.embedding <=> CAST(@emb AS vector)) AS sim
		FROM episodes e WHERE `+EpisodeFilter("e", t)+` AND e.embedding IS NOT NULL
		ORDER BY e.embedding <=> CAST(@emb AS vector) LIMIT @n`,
		params(s, t, pgx.NamedArgs{"emb": VecLiteral(emb), "n": limit}))
}

// EpisodesByFTS is retriever C (full text).
func EpisodesByFTS(ctx context.Context, q Querier, s Scope, t Temporal, tsq string, limit int) ([]Episode, error) {
	if tsq == "" {
		return nil, nil
	}
	return episodes(ctx, q, `SELECT `+epCols+`, ts_rank_cd(e.content_tsv, q)::float8 AS rank
		FROM episodes e, to_tsquery('english', @tsq) q
		WHERE `+EpisodeFilter("e", t)+` AND e.content_tsv @@ q
		ORDER BY rank DESC LIMIT @n`,
		params(s, t, pgx.NamedArgs{"tsq": tsq, "n": limit}))
}

// ProvenanceFor returns provenance per fact id, oldest first.
func ProvenanceFor(ctx context.Context, q Querier, factIDs []string) (map[string][]Provenance, error) {
	out := map[string][]Provenance{}
	if len(factIDs) == 0 {
		return out, nil
	}
	rows, err := q.Query(ctx, `SELECT fact_id::text, episode_id::text, quote_snippet, char_start, char_end
		FROM fact_provenance WHERE fact_id = ANY($1::uuid[]) ORDER BY created_at`, factIDs)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var fid string
		var p Provenance
		if err := rows.Scan(&fid, &p.EpisodeID, &p.Quote, &p.CharStart, &p.CharEnd); err != nil {
			return nil, err
		}
		out[fid] = append(out[fid], p)
	}
	return out, rows.Err()
}

// Entity is an entity row.
type Entity struct {
	ID            string `json:"id"`
	CanonicalName string `json:"canonical_name"`
	EntityType    string `json:"entity_type"`
}

// EntityTimeline returns the entity and every fact touching it (ACL-filtered), oldest first.
func EntityTimeline(ctx context.Context, q Querier, s Scope, entityID string) (*Entity, []Fact, error) {
	var e Entity
	err := q.QueryRow(ctx, `SELECT id::text, canonical_name, entity_type FROM entities
		WHERE id = $1::uuid AND tenant_id = $2 AND user_id = $3`, entityID, s.TenantID, s.UserID).
		Scan(&e.ID, &e.CanonicalName, &e.EntityType)
	if err == pgx.ErrNoRows {
		return nil, nil, nil
	}
	if err != nil {
		return nil, nil, err
	}
	fs, err := facts(ctx, q, `SELECT `+factCols+`, f.superseded_by_id::text AS superseded_by_id
		`+factJoin+`
		WHERE `+acl("f")+`
		  AND (f.subject_entity_id = CAST(@eid AS uuid) OR f.object_entity_id = CAST(@eid AS uuid))
		ORDER BY f.valid_from, f.ingested_at`,
		pgx.NamedArgs{"tenant_id": s.TenantID, "user_id": s.UserID, "agent_id": s.AgentID,
			"min_tier": s.MinTrustTier, "eid": entityID})
	return &e, fs, err
}

// Dedupe keeps the first occurrence of each string, in order.
func Dedupe(xs []string) []string {
	seen := make(map[string]bool, len(xs))
	out := xs[:0:0]
	for _, x := range xs {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	return out
}
