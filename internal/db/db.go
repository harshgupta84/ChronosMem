// Package db holds the connection pool, the per-user write lock and shared SQL helpers.
package db

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Querier is satisfied by *pgxpool.Pool, *pgxpool.Conn and pgx.Tx.
type Querier interface {
	Exec(ctx context.Context, sql string, args ...any) (pgconn.CommandTag, error)
	Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error)
	QueryRow(ctx context.Context, sql string, args ...any) pgx.Row
}

// Open creates a pool. Retrieval fans queries out over several connections, so the pool
// is sized for concurrency rather than one connection per request.
func Open(ctx context.Context, dsn string) (*pgxpool.Pool, error) {
	cfg, err := pgxpool.ParseConfig(dsn)
	if err != nil {
		return nil, err
	}
	if cfg.MaxConns < 20 {
		cfg.MaxConns = 20
	}
	cfg.HealthCheckPeriod = 30 * time.Second
	return pgxpool.NewWithConfig(ctx, cfg)
}

// LockUser serializes write decisions per (tenant, user).
//
// Every write decision (trust gate, single-slot supersession, entity get-or-create, first
// cardinality label) reads the user's current state and then writes based on it. A
// transaction-scoped advisory lock serializes those read-decide-write sections:
//   - held only inside the short commit transaction, never across an LLM call
//   - different users never block each other
//   - released automatically at COMMIT / ROLLBACK
func LockUser(ctx context.Context, tx pgx.Tx, tenantID, userID string) error {
	_, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtextextended($1, 0))`,
		"chronos:user:"+tenantID+"\x1f"+userID)
	return err
}

// VecLiteral renders a pgvector literal ("[0.1,0.2]"); nil -> SQL NULL.
func VecLiteral(v []float32) *string {
	if v == nil {
		return nil
	}
	var b strings.Builder
	b.Grow(len(v) * 10)
	b.WriteByte('[')
	for i, x := range v {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.FormatFloat(float64(x), 'g', 7, 32))
	}
	b.WriteByte(']')
	s := b.String()
	return &s
}

// Nullable returns nil for "" so optional text maps to SQL NULL.
func Nullable(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

// Audit appends one row to the append-only audit log.
func Audit(ctx context.Context, q Querier, tenantID, userID, agentID, action, factID,
	episodeID, reason string, meta map[string]any) error {
	if meta == nil {
		meta = map[string]any{}
	}
	b, err := json.Marshal(meta)
	if err != nil {
		return err
	}
	_, err = q.Exec(ctx, `INSERT INTO memory_audit_log (tenant_id, user_id, agent_id, action,
		fact_id, episode_id, reason, metadata)
		VALUES ($1, $2, $3, $4, $5::uuid, $6::uuid, $7, $8::jsonb)`,
		tenantID, userID, agentID, action, Nullable(factID), Nullable(episodeID), reason, string(b))
	return err
}
