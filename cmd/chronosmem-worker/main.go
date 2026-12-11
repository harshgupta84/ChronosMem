// Command chronosmem-worker runs the cold-path job queue: a pool of goroutines claiming
// jobs with FOR UPDATE SKIP LOCKED (reextraction of failed episodes, embedding repair,
// user profile cache). Run any number of replicas.
package main

import (
	"context"
	"log/slog"
	"os"
	"os/signal"
	"syscall"

	"github.com/harshgupta84/chronosmem/internal/app"
	"github.com/harshgupta84/chronosmem/internal/config"
	"github.com/harshgupta84/chronosmem/internal/jobs"
)

func main() {
	slog.SetDefault(slog.New(slog.NewJSONHandler(os.Stdout, nil)))
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	s := config.Load()
	a, err := app.New(ctx, s)
	if err != nil {
		slog.Error("worker init failed", "err", err)
		os.Exit(1)
	}
	defer a.Close()
	w := &jobs.Worker{
		Pool:         a.Pool,
		Handlers:     a.JobHandlers(),
		Concurrency:  s.WorkerConcurrency,
		PollInterval: s.WorkerPollInterval,
		Schedules:    a.Schedules(),
	}
	if err := w.Run(ctx); err != nil {
		slog.Error("worker exited", "err", err)
		os.Exit(1)
	}
}
