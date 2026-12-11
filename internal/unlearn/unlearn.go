// Package unlearn is provenance-tracked cascading unlearning & supersession rollback
// (Plan.md 6.4).
//
// Everything runs in ONE transaction (invariants 8/11):
//  1. tombstone the episodes (deleted_at = NOW(); optional hard purge of content + embedding)
//  2. drop their fact_provenance links
//  3. facts with no remaining live provenance are orphans:
//     - facts they superseded are re-activated (ROLLBACK_REACTIVATE)
//     - the orphans are deleted (UNLEARN)
//     facts still backed by another live episode are kept
//
// Audit rows never carry the forgotten content (no fact_text / quotes).
package unlearn

import (
	"context"
	"fmt"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/harshgupta84/chronosmem/internal/db"
	"github.com/harshgupta84/chronosmem/internal/profile"
)

const (
	visible = "(visibility IN ('shared_user', 'shared_org') OR agent_id = @agent_id)"
	purged  = "[purged]"
)

// Result lists what changed.
type Result struct {
	EpisodesDeleted   []string `json:"episodes_deleted"`
	FactsUnlearned    []string `json:"facts_unlearned"`
	FactsKept         []string `json:"facts_kept_corroborated"` // still corroborated elsewhere
	FactsReactivated  []string `json:"facts_reactivated"`
	FactsRelinked     []string `json:"facts_relinked"`   // re-pointed to a later live fact
	FactsDowngraded   []string `json:"facts_downgraded"` // tier lowered to remaining sources
}

func newResult() *Result {
	return &Result{EpisodesDeleted: []string{}, FactsUnlearned: []string{}, FactsKept: []string{},
		FactsReactivated: []string{}, FactsRelinked: []string{}, FactsDowngraded: []string{}}
}

// Episodes forgets the given episodes.
func Episodes(ctx context.Context, pool *pgxpool.Pool, s db.Scope, ids []string, purge bool) (*Result, error) {
	return run(ctx, pool, s, purge, "id = ANY(CAST(@ids AS uuid[]))", pgx.NamedArgs{"ids": ids})
}

// Source forgets every episode of a source_uri (a revoked document or email thread).
func Source(ctx context.Context, pool *pgxpool.Pool, s db.Scope, uri string, purge bool) (*Result, error) {
	return run(ctx, pool, s, purge, "source_uri = @uri", pgx.NamedArgs{"uri": uri})
}

func run(ctx context.Context, pool *pgxpool.Pool, s db.Scope, purge bool, where string, params pgx.NamedArgs) (*Result, error) {
	var res *Result
	err := pgx.BeginFunc(ctx, pool, func(tx pgx.Tx) error {
		var err error
		res, err = unlearn(ctx, tx, s, purge, where, params)
		return err
	})
	return res, err
}

func collectStrings(rows pgx.Rows, err error) ([]string, error) {
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, pgx.RowTo[string])
}

func unlearn(ctx context.Context, tx pgx.Tx, s db.Scope, purge bool, where string, params pgx.NamedArgs) (*Result, error) {
	res := newResult()
	audit := func(action, factID, episodeID, reason string, meta map[string]any) error {
		return db.Audit(ctx, tx, s.TenantID, s.UserID, s.AgentID, action, factID, episodeID, reason, meta)
	}
	// Same per-user lock as ingest: a rollback must not interleave with a concurrent
	// supersession (it could reactivate a fact while a new one replaces it).
	if err := db.LockUser(ctx, tx, s.TenantID, s.UserID); err != nil {
		return nil, err
	}

	// 1. Lock + tombstone the target episodes (scoped by tenant/user/visibility).
	args := pgx.NamedArgs{"tenant_id": s.TenantID, "user_id": s.UserID, "agent_id": s.AgentID, "purge": purge}
	for k, v := range params {
		args[k] = v
	}
	epIDs, err := collectStrings(tx.Query(ctx, `SELECT id::text FROM episodes
		WHERE tenant_id = @tenant_id AND user_id = @user_id AND `+visible+`
		  AND `+where+` AND (deleted_at IS NULL OR @purge)
		ORDER BY id FOR UPDATE`, args))
	if err != nil || len(epIDs) == 0 {
		return res, err
	}
	res.EpisodesDeleted = epIDs
	// The cached profile may quote facts about to be forgotten: drop it in this same
	// transaction (no ghost copies); the worker rebuilds it.
	if err := profile.Invalidate(ctx, tx, s.TenantID, s.UserID); err != nil {
		return nil, err
	}
	if _, err := tx.Exec(ctx, `UPDATE episodes SET deleted_at = COALESCE(deleted_at, NOW()),
			raw_content = CASE WHEN $1 THEN $2 ELSE raw_content END,
			embedding   = CASE WHEN $1 THEN NULL ELSE embedding END
		WHERE id = ANY($3::uuid[])`, purge, purged, epIDs); err != nil {
		return nil, err
	}

	// 2. Drop provenance links; remember which facts were touched.
	affected, err := collectStrings(tx.Query(ctx, `DELETE FROM fact_provenance
		WHERE episode_id = ANY($1::uuid[]) RETURNING fact_id::text`, epIDs))
	if err != nil {
		return nil, err
	}
	affected = db.Dedupe(affected)

	// 3. Orphans = affected facts with no remaining LIVE provenance. Lock them.
	orphans := map[string]*string{} // fact_id -> superseded_by_id
	var orphanOrder []string
	if len(affected) > 0 {
		rows, err := tx.Query(ctx, `SELECT f.id::text, f.superseded_by_id::text FROM facts f
			WHERE f.id = ANY($1::uuid[])
			  AND NOT EXISTS (SELECT 1 FROM fact_provenance p JOIN episodes e ON e.id = p.episode_id
			                  WHERE p.fact_id = f.id AND e.deleted_at IS NULL)
			ORDER BY f.id FOR UPDATE`, affected)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var id string
			var succ *string
			if err := rows.Scan(&id, &succ); err != nil {
				rows.Close()
				return nil, err
			}
			orphans[id] = succ
			orphanOrder = append(orphanOrder, id)
		}
		if err := rows.Err(); err != nil {
			return nil, err
		}
	}
	var kept []string
	for _, f := range affected {
		if _, ok := orphans[f]; !ok {
			kept = append(kept, f)
		}
	}
	reasons := map[string]string{}
	for id := range orphans {
		reasons[id] = "no remaining live provenance"
	}

	// 3b. No trust laundering: a surviving fact cannot keep a tier higher than its remaining
	//     live sources. If the lowered fact had superseded a higher-tier fact, that
	//     supersession would have been blocked by the gate, so it is unwound.
	if len(kept) > 0 {
		if _, err := tx.Exec(ctx, `SELECT id FROM facts WHERE id = ANY($1::uuid[]) ORDER BY id FOR UPDATE`, kept); err != nil {
			return nil, err
		}
		type lowered struct {
			id            string
			from, to      int
			superseededBy *string
		}
		rows, err := tx.Query(ctx, `SELECT f.id::text, f.trust_tier, MAX(e.trust_tier), f.superseded_by_id::text
			FROM facts f
			JOIN fact_provenance p ON p.fact_id = f.id
			JOIN episodes e ON e.id = p.episode_id AND e.deleted_at IS NULL
			WHERE f.id = ANY($1::uuid[])
			GROUP BY f.id HAVING MAX(e.trust_tier) < f.trust_tier`, kept)
		if err != nil {
			return nil, err
		}
		ls, err := pgx.CollectRows(rows, func(r pgx.CollectableRow) (lowered, error) {
			var l lowered
			return l, r.Scan(&l.id, &l.from, &l.to, &l.superseededBy)
		})
		if err != nil {
			return nil, err
		}
		for _, l := range ls {
			if _, err := tx.Exec(ctx, `UPDATE facts SET trust_tier = $1 WHERE id = $2::uuid`, l.to, l.id); err != nil {
				return nil, err
			}
			res.FactsDowngraded = append(res.FactsDowngraded, l.id)
			if err := audit("TRUST_DOWNGRADE", l.id, "", fmt.Sprintf(
				"tier %d -> %d: higher-tier source unlearned", l.from, l.to),
				map[string]any{"episodes": epIDs, "from": l.from, "to": l.to}); err != nil {
				return nil, err
			}
			var one int
			err := tx.QueryRow(ctx, `SELECT 1 FROM facts WHERE superseded_by_id = $1::uuid
				AND trust_tier > $2 LIMIT 1`, l.id, l.to).Scan(&one)
			if err == nil {
				orphans[l.id] = l.superseededBy
				orphanOrder = append(orphanOrder, l.id)
				reasons[l.id] = fmt.Sprintf("supersession no longer justified: tier %d cannot "+
					"replace a higher-tier fact", l.to)
			} else if err != pgx.ErrNoRows {
				return nil, err
			}
		}
	}
	for _, f := range kept {
		if _, ok := orphans[f]; !ok {
			res.FactsKept = append(res.FactsKept, f)
		}
	}

	if len(orphans) > 0 {
		if err := rollbackSupersessions(ctx, tx, s, orphans, epIDs, res, audit); err != nil {
			return nil, err
		}
		for _, id := range orphanOrder {
			if err := audit("UNLEARN", id, "", reasons[id], map[string]any{"episodes": epIDs}); err != nil {
				return nil, err
			}
		}
		if _, err := tx.Exec(ctx, `DELETE FROM facts WHERE id = ANY($1::uuid[])`, orphanOrder); err != nil {
			return nil, err
		}
		res.FactsUnlearned = orphanOrder
	}

	for _, ep := range epIDs {
		reason := "episode deleted"
		if purge {
			reason = "episode purged"
		}
		if err := audit("UNLEARN", "", ep, reason, map[string]any{}); err != nil {
			return nil, err
		}
	}
	return res, nil
}

// rollbackSupersessions restores facts that orphaned facts had superseded. For a
// predecessor P (not itself an orphan) whose superseder chain ends:
//   - at nothing  -> fully re-activate P (valid_to / superseded_* cleared)
//   - at a live G -> P stays closed but is re-pointed to G (valid_to = G.valid_from)
func rollbackSupersessions(ctx context.Context, tx pgx.Tx, s db.Scope, orphans map[string]*string,
	epIDs []string, res *Result, audit func(action, factID, episodeID, reason string, meta map[string]any) error) error {
	ids := make([]string, 0, len(orphans))
	for id := range orphans {
		ids = append(ids, id)
	}
	rows, err := tx.Query(ctx, `SELECT id::text, superseded_by_id::text FROM facts
		WHERE superseded_by_id = ANY($1::uuid[]) AND id <> ALL($1::uuid[])
		  AND tenant_id = $2 AND user_id = $3
		ORDER BY id FOR UPDATE`, ids, s.TenantID, s.UserID)
	if err != nil {
		return err
	}
	type pred struct{ id, succ string }
	preds, err := pgx.CollectRows(rows, func(r pgx.CollectableRow) (pred, error) {
		var p pred
		return p, r.Scan(&p.id, &p.succ)
	})
	if err != nil {
		return err
	}
	resolved := make([]struct {
		id   string
		succ *string
	}, len(preds))
	liveSucc := map[string]bool{}
	for i, p := range preds {
		cur := &p.succ
		seen := map[string]bool{}
		for cur != nil {
			next, isOrphan := orphans[*cur]
			if !isOrphan || seen[*cur] {
				break
			}
			seen[*cur] = true
			cur = next // follow the chain through forgotten facts
		}
		resolved[i].id, resolved[i].succ = p.id, cur
		if cur != nil {
			liveSucc[*cur] = true
		}
	}
	validFrom := map[string]any{}
	if len(liveSucc) > 0 {
		list := make([]string, 0, len(liveSucc))
		for id := range liveSucc {
			list = append(list, id)
		}
		rows, err := tx.Query(ctx, `SELECT id::text, valid_from FROM facts WHERE id = ANY($1::uuid[])`, list)
		if err != nil {
			return err
		}
		for rows.Next() {
			var id string
			var vf any
			if err := rows.Scan(&id, &vf); err != nil {
				rows.Close()
				return err
			}
			validFrom[id] = vf
		}
		if err := rows.Err(); err != nil {
			return err
		}
	}
	for _, r := range resolved {
		vf, live := any(nil), false
		if r.succ != nil {
			vf, live = validFrom[*r.succ]
		}
		if !live {
			if _, err := tx.Exec(ctx, `UPDATE facts SET valid_to = NULL, superseded_at = NULL,
				superseded_by_id = NULL WHERE id = $1::uuid`, r.id); err != nil {
				return err
			}
			res.FactsReactivated = append(res.FactsReactivated, r.id)
			if err := audit("ROLLBACK_REACTIVATE", r.id, "", "superseding fact unlearned",
				map[string]any{"episodes": epIDs}); err != nil {
				return err
			}
			continue
		}
		if _, err := tx.Exec(ctx, `UPDATE facts SET valid_to = $1, superseded_by_id = $2::uuid
			WHERE id = $3::uuid`, vf, *r.succ, r.id); err != nil {
			return err
		}
		res.FactsRelinked = append(res.FactsRelinked, r.id)
		if err := audit("ROLLBACK_REACTIVATE", r.id, "", "superseding fact unlearned; re-linked to later fact",
			map[string]any{"episodes": epIDs, "relinked_to": *r.succ}); err != nil {
			return err
		}
	}
	return nil
}
