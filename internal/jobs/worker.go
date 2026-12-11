package jobs

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"strconv"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Handler runs one job. Returning an error retries it with backoff.
type Handler func(ctx context.Context, j Job) error

// ErrPermanent wraps errors that must not be retried.
var ErrPermanent = errors.New("permanent job failure")

// Worker is a pool of goroutines draining the queue.
type Worker struct {
	Pool         *pgxpool.Pool
	Handlers     map[string]Handler
	Concurrency  int
	PollInterval time.Duration // fallback when a NOTIFY is missed
	JobTimeout   time.Duration // per-job deadline
	StaleAfter   time.Duration // running longer than this = worker died; requeue
	ID           string
	// Periodic producers (e.g. the embedding-repair scan); each runs on its own ticker.
	Schedules []Schedule
}

// Schedule is a periodic task run by the worker process.
type Schedule struct {
	Name  string
	Every time.Duration
	Run   func(ctx context.Context) error
}

func (w *Worker) defaults() {
	if w.Concurrency <= 0 {
		w.Concurrency = 4
	}
	if w.PollInterval <= 0 {
		w.PollInterval = 2 * time.Second
	}
	if w.JobTimeout <= 0 {
		w.JobTimeout = 10 * time.Minute
	}
	if w.StaleAfter <= 0 {
		w.StaleAfter = w.JobTimeout + time.Minute
	}
	if w.ID == "" {
		host, _ := os.Hostname()
		w.ID = host + ":" + strconv.Itoa(os.Getpid())
	}
}

// Run blocks until ctx is cancelled. In-flight jobs finish (bounded by JobTimeout) before
// Run returns; no new jobs are claimed after cancellation.
func (w *Worker) Run(ctx context.Context) error {
	w.defaults()
	wake := make(chan struct{}, w.Concurrency)
	signal := func() {
		for range w.Concurrency {
			select {
			case wake <- struct{}{}:
			default:
			}
		}
	}

	var wg sync.WaitGroup
	wg.Add(1)
	go func() { defer wg.Done(); w.listen(ctx, signal) }()
	wg.Add(1)
	go func() { defer wg.Done(); w.reap(ctx) }()
	for _, s := range w.Schedules {
		wg.Add(1)
		go func() { defer wg.Done(); w.schedule(ctx, s, signal) }()
	}
	for i := range w.Concurrency {
		wg.Add(1)
		go func() { defer wg.Done(); w.loop(ctx, i, wake) }()
	}
	slog.Info("worker started", "id", w.ID, "concurrency", w.Concurrency, "kinds", len(w.Handlers))
	wg.Wait()
	slog.Info("worker stopped", "id", w.ID)
	return nil
}

// listen holds one connection on LISTEN so idle goroutines wake as soon as a job arrives.
func (w *Worker) listen(ctx context.Context, signal func()) {
	for ctx.Err() == nil {
		err := func() error {
			conn, err := w.Pool.Acquire(ctx)
			if err != nil {
				return err
			}
			defer conn.Release()
			if _, err := conn.Exec(ctx, "LISTEN "+Channel); err != nil {
				return err
			}
			for {
				if _, err := conn.Conn().WaitForNotification(ctx); err != nil {
					return err
				}
				signal()
			}
		}()
		if ctx.Err() == nil {
			slog.Warn("job listener reconnecting", "err", err)
			sleepCtx(ctx, time.Second)
		}
	}
}

func sleepCtx(ctx context.Context, d time.Duration) {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
	case <-t.C:
	}
}

func (w *Worker) loop(ctx context.Context, slot int, wake <-chan struct{}) {
	for ctx.Err() == nil {
		j, err := w.claim(ctx)
		if err != nil {
			if ctx.Err() == nil {
				slog.Error("claim failed", "err", err)
				sleepCtx(ctx, w.PollInterval)
			}
			continue
		}
		if j == nil {
			t := time.NewTimer(w.PollInterval)
			select {
			case <-ctx.Done():
			case <-wake:
			case <-t.C:
			}
			t.Stop()
			continue
		}
		w.execute(j, slot)
	}
}

func (w *Worker) claim(ctx context.Context) (*Job, error) {
	var j Job
	var user *string
	var payload []byte
	err := w.Pool.QueryRow(ctx, `UPDATE jobs SET status = 'running', attempts = attempts + 1,
			locked_at = NOW(), locked_by = $1, updated_at = NOW()
		WHERE id = (SELECT id FROM jobs WHERE status = 'pending' AND run_after <= NOW()
		            ORDER BY run_after, id FOR UPDATE SKIP LOCKED LIMIT 1)
		RETURNING id, kind, tenant_id, user_id, payload, COALESCE(dedupe_key, ''), attempts, max_attempts`,
		w.ID).Scan(&j.ID, &j.Kind, &j.TenantID, &user, &payload, &j.DedupeKey, &j.Attempts, &j.MaxAttempts)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if user != nil {
		j.UserID = *user
	}
	_ = json.Unmarshal(payload, &j.Payload)
	return &j, nil
}

// execute runs one job on a context detached from shutdown, so a SIGTERM lets it finish.
func (w *Worker) execute(j *Job, slot int) {
	ctx, cancel := context.WithTimeout(context.Background(), w.JobTimeout)
	defer cancel()
	start := time.Now()
	log := slog.With("job_id", j.ID, "kind", j.Kind, "tenant", j.TenantID, "attempt", j.Attempts, "slot", slot)
	h, ok := w.Handlers[j.Kind]
	var err error
	if !ok {
		err = fmt.Errorf("%w: no handler for kind %q", ErrPermanent, j.Kind)
	} else {
		err = safeRun(ctx, h, *j)
	}
	if err == nil {
		if _, e := w.Pool.Exec(ctx, `UPDATE jobs SET status = 'done', last_error = NULL,
			locked_at = NULL, updated_at = NOW() WHERE id = $1`, j.ID); e != nil {
			log.Error("mark done failed", "err", e)
		}
		log.Info("job done", "ms", time.Since(start).Milliseconds())
		return
	}
	permanent := errors.Is(err, ErrPermanent) || j.Attempts >= j.MaxAttempts
	backoff := time.Duration(1<<min(j.Attempts, 8)) * 15 * time.Second // 30s, 1m, 2m ... ~1h
	msg := err.Error()
	if len(msg) > 1000 {
		msg = msg[:1000]
	}
	if permanent {
		_, e := w.Pool.Exec(ctx, `UPDATE jobs SET status = 'failed', last_error = $2,
			locked_at = NULL, updated_at = NOW() WHERE id = $1`, j.ID, msg)
		log.Error("job failed permanently", "err", err, "update_err", e)
		return
	}
	// Back to pending; if an identical job is already pending, this one is redundant.
	_, e := w.Pool.Exec(ctx, `UPDATE jobs SET status = 'pending', last_error = $2, locked_at = NULL,
			run_after = NOW() + $3::interval, updated_at = NOW()
		WHERE id = $1 AND NOT EXISTS (SELECT 1 FROM jobs p WHERE p.status = 'pending'
		                              AND p.dedupe_key = jobs.dedupe_key)`,
		j.ID, msg, fmt.Sprintf("%d seconds", int(backoff.Seconds())))
	if e == nil {
		_, e = w.Pool.Exec(ctx, `UPDATE jobs SET status = 'done', last_error = 'coalesced into pending duplicate',
			locked_at = NULL, updated_at = NOW() WHERE id = $1 AND status = 'running'`, j.ID)
	}
	log.Warn("job failed; will retry", "err", err, "retry_in", backoff, "update_err", e)
}

func safeRun(ctx context.Context, h Handler, j Job) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("%w: panic: %v", ErrPermanent, r)
		}
	}()
	return h(ctx, j)
}

// reap requeues jobs whose worker died mid-run.
func (w *Worker) reap(ctx context.Context) {
	t := time.NewTicker(time.Minute)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		tag, err := w.Pool.Exec(ctx, `UPDATE jobs SET status = 'pending', locked_at = NULL,
				last_error = 'requeued: worker lost', updated_at = NOW()
			WHERE status = 'running' AND locked_at < NOW() - $1::interval
			  AND NOT EXISTS (SELECT 1 FROM jobs p WHERE p.status = 'pending' AND p.dedupe_key = jobs.dedupe_key)`,
			fmt.Sprintf("%d seconds", int(w.StaleAfter.Seconds())))
		if err != nil {
			slog.Warn("reaper failed", "err", err)
		} else if tag.RowsAffected() > 0 {
			slog.Warn("requeued stale jobs", "count", tag.RowsAffected())
		}
	}
}

func (w *Worker) schedule(ctx context.Context, s Schedule, signal func()) {
	if s.Every <= 0 {
		return
	}
	t := time.NewTicker(s.Every)
	defer t.Stop()
	for {
		if err := s.Run(ctx); err != nil && ctx.Err() == nil {
			slog.Warn("scheduled task failed", "name", s.Name, "err", err)
		}
		signal()
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}
