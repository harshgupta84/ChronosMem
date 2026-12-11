// Package profile maintains the pre-rendered user profile cache (Plan.md 6.2 cold path):
// a compact block (< ~300 tokens) of a user's current, high-trust facts for low-latency
// system-prompt injection. Built by the worker; never contains private_agent facts (the
// cache is shared by every agent of the tenant) or facts below VERIFIED_SYSTEM.
//
// Unlearning deletes the cached row in its own transaction, so forgotten facts never
// survive here (invariant 11); the worker rebuilds it afterwards.
package profile

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/harshgupta84/chronosmem/internal/db"
	"github.com/harshgupta84/chronosmem/internal/trust"
)

const (
	// TokenBudget caps the rendered block.
	TokenBudget = 300
	// MinTier: only verified facts go into the always-injected profile.
	MinTier = trust.VerifiedSystem
)

// Profile is a cached profile.
type Profile struct {
	TenantID string    `json:"-"`
	UserID   string    `json:"user_id"`
	Text     string    `json:"profile"`
	FactIDs  []string  `json:"fact_ids"`
	Tokens   int       `json:"token_estimate"`
	BuiltAt  time.Time `json:"built_at"`
}

func estTokens(s string) int { return max(1, len([]rune(s))/4) }

// Build renders and stores the profile for one user.
func Build(ctx context.Context, pool *pgxpool.Pool, tenantID, userID string, now time.Time) (*Profile, error) {
	rows, err := pool.Query(ctx, `SELECT f.id::text, f.fact_text FROM facts f
		WHERE f.tenant_id = $1 AND f.user_id = $2
		  AND f.visibility IN ('shared_user', 'shared_org') AND f.trust_tier >= $3
		  AND f.superseded_at IS NULL AND f.fact_category <> 'event'
		  AND f.valid_from <= $4 AND (f.valid_to IS NULL OR f.valid_to > $4)
		ORDER BY f.trust_tier DESC, (f.fact_category = 'behavioral_rule') DESC,
		         f.predicate, f.valid_from DESC
		LIMIT 200`, tenantID, userID, int(MinTier), now)
	if err != nil {
		return nil, err
	}
	type row struct{ id, text string }
	rs, err := pgx.CollectRows(rows, func(r pgx.CollectableRow) (row, error) {
		var x row
		return x, r.Scan(&x.id, &x.text)
	})
	if err != nil {
		return nil, err
	}
	p := &Profile{TenantID: tenantID, UserID: userID, FactIDs: []string{}, BuiltAt: now}
	var lines []string
	used := 0
	for _, r := range rs {
		line := "- " + strings.TrimSpace(r.text)
		cost := estTokens(line)
		if used+cost > TokenBudget {
			break
		}
		lines = append(lines, line)
		p.FactIDs = append(p.FactIDs, r.id)
		used += cost
	}
	p.Text = strings.Join(lines, "\n")
	p.Tokens = used
	_, err = pool.Exec(ctx, `INSERT INTO user_profiles (tenant_id, user_id, profile_text, fact_ids, token_est, built_at)
		VALUES ($1, $2, $3, $4::uuid[], $5, $6)
		ON CONFLICT (tenant_id, user_id) DO UPDATE SET profile_text = EXCLUDED.profile_text,
			fact_ids = EXCLUDED.fact_ids, token_est = EXCLUDED.token_est, built_at = EXCLUDED.built_at`,
		tenantID, userID, p.Text, p.FactIDs, p.Tokens, now)
	return p, err
}

// Get returns the cached profile, building it on a miss.
func Get(ctx context.Context, pool *pgxpool.Pool, tenantID, userID string) (*Profile, error) {
	p := &Profile{TenantID: tenantID, UserID: userID}
	err := pool.QueryRow(ctx, `SELECT profile_text, fact_ids::text[], token_est, built_at
		FROM user_profiles WHERE tenant_id = $1 AND user_id = $2`, tenantID, userID).
		Scan(&p.Text, &p.FactIDs, &p.Tokens, &p.BuiltAt)
	if errors.Is(err, pgx.ErrNoRows) {
		return Build(ctx, pool, tenantID, userID, time.Now().UTC())
	}
	return p, err
}

// Invalidate drops the cached profile (call inside the transaction that forgets facts).
func Invalidate(ctx context.Context, q db.Querier, tenantID, userID string) error {
	_, err := q.Exec(ctx, `DELETE FROM user_profiles WHERE tenant_id = $1 AND user_id = $2`, tenantID, userID)
	return err
}
