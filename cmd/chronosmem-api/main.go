// Command chronosmem-api serves the REST API.
package main

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/harshgupta84/chronosmem/internal/api"
	"github.com/harshgupta84/chronosmem/internal/app"
	"github.com/harshgupta84/chronosmem/internal/config"
	"github.com/harshgupta84/chronosmem/internal/migrate"
)

func main() {
	slog.SetDefault(slog.New(slog.NewJSONHandler(os.Stdout, nil)))
	if err := run(); err != nil {
		slog.Error("api exited", "err", err)
		os.Exit(1)
	}
}

func run() error {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	s := config.Load()
	a, err := app.New(ctx, s)
	if err != nil {
		return err
	}
	defer a.Close()
	if os.Getenv("MIGRATE_ON_START") == "true" {
		if _, err := migrate.Up(ctx, a.Pool); err != nil {
			return err
		}
	}
	srv := &http.Server{
		Addr:              s.HTTPAddr,
		Handler:           (&api.Server{App: a}).Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       60 * time.Second,
		WriteTimeout:      10 * time.Minute, // long sessions run many sequential LLM calls
		IdleTimeout:       2 * time.Minute,
	}
	errc := make(chan error, 1)
	go func() {
		slog.Info("api listening", "addr", s.HTTPAddr, "version", api.Version)
		errc <- srv.ListenAndServe()
	}()
	select {
	case err := <-errc:
		if !errors.Is(err, http.ErrServerClosed) {
			return err
		}
	case <-ctx.Done():
		slog.Info("shutting down")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		return srv.Shutdown(shutdownCtx)
	}
	return nil
}
