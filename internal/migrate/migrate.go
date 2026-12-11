// Package migrate applies the embedded SQL migrations. It replaces Alembic and adopts a
// database Alembic already migrated: versions <= alembic_version are marked applied.
package migrate

import (
	"context"
	"fmt"
	"io/fs"
	"log/slog"
	"sort"
	"strings"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/harshgupta84/chronosmem/migrations"
)

type migration struct {
	version string // "0001"
	name    string
	sql     string
}

func load() ([]migration, error) {
	entries, err := fs.ReadDir(migrations.FS, ".")
	if err != nil {
		return nil, err
	}
	var out []migration
	for _, e := range entries {
		if !strings.HasSuffix(e.Name(), ".sql") {
			continue
		}
		b, err := migrations.FS.ReadFile(e.Name())
		if err != nil {
			return nil, err
		}
		version, _, _ := strings.Cut(e.Name(), "_")
		out = append(out, migration{version, strings.TrimSuffix(e.Name(), ".sql"), string(b)})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].version < out[j].version })
	return out, nil
}

// Up applies every pending migration, each in its own transaction, under an advisory lock
// so concurrent migrators (api + worker + migrate containers) never race.
func Up(ctx context.Context, pool *pgxpool.Pool) ([]string, error) {
	ms, err := load()
	if err != nil {
		return nil, err
	}
	conn, err := pool.Acquire(ctx)
	if err != nil {
		return nil, err
	}
	defer conn.Release()
	if _, err := conn.Exec(ctx, `SELECT pg_advisory_lock(hashtext('chronos:migrate'))`); err != nil {
		return nil, err
	}
	defer conn.Exec(context.Background(), `SELECT pg_advisory_unlock(hashtext('chronos:migrate'))`)

	if _, err := conn.Exec(ctx, `CREATE TABLE IF NOT EXISTS schema_migrations (
		version TEXT PRIMARY KEY, name TEXT NOT NULL,
		applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())`); err != nil {
		return nil, err
	}
	if err := adoptAlembic(ctx, conn.Conn(), ms); err != nil {
		return nil, err
	}
	applied := map[string]bool{}
	rows, err := conn.Query(ctx, `SELECT version FROM schema_migrations`)
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		var v string
		if err := rows.Scan(&v); err != nil {
			return nil, err
		}
		applied[v] = true
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	var done []string
	for _, m := range ms {
		if applied[m.version] {
			continue
		}
		err := pgx.BeginFunc(ctx, conn.Conn(), func(tx pgx.Tx) error {
			if _, err := tx.Exec(ctx, m.sql); err != nil {
				return err
			}
			_, err := tx.Exec(ctx, `INSERT INTO schema_migrations (version, name) VALUES ($1, $2)`,
				m.version, m.name)
			return err
		})
		if err != nil {
			return done, fmt.Errorf("migration %s: %w", m.name, err)
		}
		slog.Info("migration applied", "name", m.name)
		done = append(done, m.name)
	}
	return done, nil
}

// adoptAlembic marks migrations already applied by the Python service's Alembic as done.
func adoptAlembic(ctx context.Context, conn *pgx.Conn, ms []migration) error {
	var n int
	if err := conn.QueryRow(ctx, `SELECT count(*) FROM schema_migrations`).Scan(&n); err != nil || n > 0 {
		return err
	}
	var exists bool
	if err := conn.QueryRow(ctx, `SELECT to_regclass('alembic_version') IS NOT NULL`).Scan(&exists); err != nil || !exists {
		return err
	}
	var head string
	if err := conn.QueryRow(ctx, `SELECT version_num FROM alembic_version LIMIT 1`).Scan(&head); err != nil {
		if err == pgx.ErrNoRows {
			return nil
		}
		return err
	}
	for _, m := range ms {
		if m.version <= head {
			if _, err := conn.Exec(ctx, `INSERT INTO schema_migrations (version, name) VALUES ($1, $2)
				ON CONFLICT DO NOTHING`, m.version, m.name); err != nil {
				return err
			}
		}
	}
	slog.Info("adopted alembic schema", "alembic_head", head)
	return nil
}
