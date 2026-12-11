// Package jobs is the cold-path job queue and worker pool (Plan.md section 4: a PostgreSQL
// SKIP LOCKED queue, zero extra infrastructure).
//
//   - producers enqueue inside their own transaction (or not) and NOTIFY the workers
//   - a pool of goroutines claims jobs with FOR UPDATE SKIP LOCKED, so any number of worker
//     processes and goroutines never take the same job
//   - failures retry with exponential backoff up to max_attempts, then park as 'failed'
//   - a reaper requeues jobs whose worker died mid-run
//   - a dedupe key coalesces bursts (e.g. one profile rebuild per user, however many
//     episodes arrive)
package jobs

import (
	"context"
	"encoding/json"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/harshgupta84/chronosmem/internal/db"
)

// Job kinds.
const (
	KindReextract      = "reextract_episode"
	KindRepair         = "repair_embeddings"
	KindProfileRebuild = "profile_rebuild"
)

// Channel is the LISTEN/NOTIFY channel that wakes idle workers.
const Channel = "chronos_jobs"

// Job is one unit of cold-path work.
type Job struct {
	ID          int64
	Kind        string
	TenantID    string
	UserID      string
	Payload     map[string]any
	DedupeKey   string
	RunAfter    time.Time // zero = now
	Attempts    int
	MaxAttempts int // 0 = default (5)
}

// Enqueue adds a job. A job whose dedupe key is already pending is dropped (coalesced).
// Returns false when coalesced.
func Enqueue(ctx context.Context, q db.Querier, j Job) (bool, error) {
	payload, err := json.Marshal(j.Payload)
	if err != nil {
		return false, err
	}
	if j.Payload == nil {
		payload = []byte("{}")
	}
	if j.MaxAttempts <= 0 {
		j.MaxAttempts = 5
	}
	var runAfter *time.Time
	if !j.RunAfter.IsZero() {
		runAfter = &j.RunAfter
	}
	tag, err := q.Exec(ctx, `WITH ins AS (
			INSERT INTO jobs (kind, tenant_id, user_id, payload, dedupe_key, max_attempts, run_after)
			VALUES ($1, $2, $3, $4::jsonb, $5, $6, COALESCE($7, NOW()))
			ON CONFLICT (dedupe_key) WHERE status = 'pending' DO NOTHING
			RETURNING id)
		SELECT pg_notify($8, $1) FROM ins`,
		j.Kind, j.TenantID, db.Nullable(j.UserID), string(payload), db.Nullable(j.DedupeKey),
		j.MaxAttempts, runAfter, Channel)
	if err != nil {
		return false, err
	}
	return tag.RowsAffected() > 0, nil
}

// Stats counts jobs by status.
func Stats(ctx context.Context, pool *pgxpool.Pool) (map[string]int, error) {
	rows, err := pool.Query(ctx, `SELECT status, count(*) FROM jobs GROUP BY status`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]int{"pending": 0, "running": 0, "done": 0, "failed": 0}
	for rows.Next() {
		var s string
		var n int
		if err := rows.Scan(&s, &n); err != nil {
			return nil, err
		}
		out[s] = n
	}
	return out, rows.Err()
}
