// Package app wires the service together: pool, LLM client, pipelines, auth and the
// cold-path job handlers shared by the API and worker binaries.
package app

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/harshgupta84/chronosmem/internal/auth"
	"github.com/harshgupta84/chronosmem/internal/config"
	"github.com/harshgupta84/chronosmem/internal/db"
	"github.com/harshgupta84/chronosmem/internal/ingest"
	"github.com/harshgupta84/chronosmem/internal/jobs"
	"github.com/harshgupta84/chronosmem/internal/llm"
	"github.com/harshgupta84/chronosmem/internal/profile"
	"github.com/harshgupta84/chronosmem/internal/retrieval"
)

// App holds the shared dependencies.
type App struct {
	Settings config.Settings
	Pool     *pgxpool.Pool
	LLM      llm.Client
	Ingest   *ingest.Pipeline
	Search   *retrieval.Engine
	Keys     *auth.Store
}

// New connects to the database and builds the providers.
func New(ctx context.Context, s config.Settings) (*App, error) {
	pool, err := db.Open(ctx, s.DatabaseURL)
	if err != nil {
		return nil, err
	}
	client, err := llm.New(ctx, s)
	if err != nil {
		pool.Close()
		return nil, err
	}
	if client == nil {
		slog.Warn("no LLM credentials configured: episodes are stored but not extracted")
	}
	a := &App{Settings: s, Pool: pool, LLM: client, Keys: auth.NewStore(pool)}
	a.Ingest = &ingest.Pipeline{Pool: pool, LLM: client, After: a.afterIngest, ChunkEmbedConcurrency: 4}
	a.Search = &retrieval.Engine{Pool: pool, Parallelism: s.RetrievalParallelism}
	if client != nil {
		a.Search.LLM = client
	}
	return a, nil
}

// Close releases the pool.
func (a *App) Close() { a.Pool.Close() }

// afterIngest enqueues cold-path follow-ups for one episode (best effort: the episode is
// already stored, a queue hiccup must not fail the request).
func (a *App) afterIngest(ctx context.Context, req ingest.Request, res *ingest.Result) {
	now := time.Now()
	enqueue := func(j jobs.Job) {
		if _, err := jobs.Enqueue(ctx, a.Pool, j); err != nil {
			slog.Warn("enqueue failed", "kind", j.Kind, "err", err)
		}
	}
	if res.Extraction == "failed" && a.Settings.ReextractOnFailure {
		enqueue(jobs.Job{Kind: jobs.KindReextract, TenantID: req.TenantID, UserID: req.UserID,
			Payload:   map[string]any{"episode_id": res.EpisodeID},
			DedupeKey: "reextract:" + res.EpisodeID, RunAfter: now.Add(time.Minute),
			MaxAttempts: a.Settings.JobMaxAttempts})
	}
	if res.Committed() {
		enqueue(jobs.Job{Kind: jobs.KindProfileRebuild, TenantID: req.TenantID, UserID: req.UserID,
			DedupeKey: "profile:" + req.TenantID + "\x1f" + req.UserID, RunAfter: now.Add(10 * time.Second)})
	}
	if len(res.Degraded) > 0 {
		enqueue(jobs.Job{Kind: jobs.KindRepair, TenantID: req.TenantID,
			DedupeKey: "repair:" + req.TenantID, RunAfter: now.Add(5 * time.Minute)})
	}
}

// AfterUnlearn rebuilds the profile that unlearning invalidated.
func (a *App) AfterUnlearn(ctx context.Context, tenantID, userID string) {
	if _, err := jobs.Enqueue(ctx, a.Pool, jobs.Job{Kind: jobs.KindProfileRebuild, TenantID: tenantID,
		UserID: userID, DedupeKey: "profile:" + tenantID + "\x1f" + userID}); err != nil {
		slog.Warn("enqueue failed", "kind", jobs.KindProfileRebuild, "err", err)
	}
}

// JobHandlers are the cold-path jobs this build can run.
func (a *App) JobHandlers() map[string]jobs.Handler {
	h := map[string]jobs.Handler{
		jobs.KindProfileRebuild: func(ctx context.Context, j jobs.Job) error {
			_, err := profile.Build(ctx, a.Pool, j.TenantID, j.UserID, time.Now().UTC())
			return err
		},
	}
	if a.LLM == nil {
		return h
	}
	h[jobs.KindReextract] = func(ctx context.Context, j jobs.Job) error {
		id, _ := j.Payload["episode_id"].(string)
		res, err := a.Ingest.Reextract(ctx, j.TenantID, j.UserID, id)
		if errors.Is(err, ingest.ErrNotFound) {
			return nil // deleted meanwhile: nothing to do
		}
		if err != nil {
			return err
		}
		if res.Extraction == "failed" {
			return fmt.Errorf("extraction failed again: %s", res.Error)
		}
		return nil
	}
	h[jobs.KindRepair] = func(ctx context.Context, j jobs.Job) error {
		done, err := ingest.RepairEmbeddings(ctx, a.Pool, a.LLM, j.TenantID, 100)
		slog.Info("embeddings repaired", "tenant", j.TenantID, "episodes", done["episodes"], "facts", done["facts"])
		return err
	}
	return h
}

// Schedules are the worker's periodic producers.
func (a *App) Schedules() []jobs.Schedule {
	if a.LLM == nil || a.Settings.RepairInterval <= 0 {
		return nil
	}
	return []jobs.Schedule{{
		Name:  "repair_scan",
		Every: a.Settings.RepairInterval,
		Run: func(ctx context.Context) error {
			// Tenants with missing vectors (provider outages, a dimension migration).
			rows, err := a.Pool.Query(ctx, `SELECT DISTINCT tenant_id FROM episodes
					WHERE embedding IS NULL AND deleted_at IS NULL
				UNION SELECT DISTINCT tenant_id FROM facts WHERE embedding IS NULL`)
			if err != nil {
				return err
			}
			tenants, err := pgx.CollectRows(rows, pgx.RowTo[string])
			if err != nil {
				return err
			}
			for _, t := range tenants {
				if _, err := jobs.Enqueue(ctx, a.Pool, jobs.Job{Kind: jobs.KindRepair, TenantID: t,
					DedupeKey: "repair:" + t}); err != nil {
					return err
				}
			}
			return nil
		},
	}}
}
