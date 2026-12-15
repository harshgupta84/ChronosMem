// Package migrate runs the embedded SQL migrations with goose (github.com/pressly/goose).
//
// Each file in migrations/ has "-- +goose Up" and "-- +goose Down" sections and runs in its
// own transaction; applied versions are recorded in goose_db_version. A Postgres advisory
// lock (goose's session locker) keeps concurrent migrators (api, worker, migrate
// containers) from racing.
//
// Databases migrated before goose are adopted on first run: versions recorded by the
// Python service's Alembic (alembic_version) or by the earlier built-in migrator
// (schema_migrations) are marked applied without re-running them.
package migrate

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"log/slog"
	"strconv"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/jackc/pgx/v5/stdlib"
	"github.com/pressly/goose/v3"
	"github.com/pressly/goose/v3/database"
	"github.com/pressly/goose/v3/lock"

	"github.com/harshgupta84/chronosmem/migrations"
)

// TableName is goose's version table.
const TableName = "goose_db_version"

func provider(pool *pgxpool.Pool) (*goose.Provider, *sql.DB, error) {
	db := stdlib.OpenDBFromPool(pool)
	locker, err := lock.NewPostgresSessionLocker()
	if err != nil {
		return nil, nil, err
	}
	p, err := goose.NewProvider(goose.DialectPostgres, db, migrations.FS,
		goose.WithSessionLocker(locker), goose.WithDisableGlobalRegistry(true))
	if err != nil {
		db.Close()
		return nil, nil, err
	}
	return p, db, nil
}

func names(rs []*goose.MigrationResult) []string {
	out := make([]string, 0, len(rs))
	for _, r := range rs {
		out = append(out, r.Source.Path)
	}
	return out
}

// Up adopts a pre-goose database if needed, then applies every pending migration.
func Up(ctx context.Context, pool *pgxpool.Pool) ([]string, error) {
	if err := adopt(ctx, pool); err != nil {
		return nil, fmt.Errorf("adopt existing schema: %w", err)
	}
	p, db, err := provider(pool)
	if err != nil {
		return nil, err
	}
	defer db.Close()
	rs, err := p.Up(ctx)
	return names(rs), err
}

// Down rolls back the most recent migration.
func Down(ctx context.Context, pool *pgxpool.Pool) ([]string, error) {
	p, db, err := provider(pool)
	if err != nil {
		return nil, err
	}
	defer db.Close()
	r, err := p.Down(ctx)
	if r == nil {
		return nil, err
	}
	return []string{r.Source.Path}, err
}

// DownTo rolls back every migration above version (0 = everything).
func DownTo(ctx context.Context, pool *pgxpool.Pool, version int64) ([]string, error) {
	p, db, err := provider(pool)
	if err != nil {
		return nil, err
	}
	defer db.Close()
	rs, err := p.DownTo(ctx, version)
	return names(rs), err
}

// Status lists every migration and whether it is applied.
func Status(ctx context.Context, pool *pgxpool.Pool) ([]*goose.MigrationStatus, error) {
	if err := adopt(ctx, pool); err != nil {
		return nil, err
	}
	p, db, err := provider(pool)
	if err != nil {
		return nil, err
	}
	defer db.Close()
	return p.Status(ctx)
}

// adopt seeds goose_db_version from alembic_version / schema_migrations when goose has
// never run on this database.
func adopt(ctx context.Context, pool *pgxpool.Pool) error {
	conn, err := pool.Acquire(ctx)
	if err != nil {
		return err
	}
	defer conn.Release()
	if _, err := conn.Exec(ctx, `SELECT pg_advisory_lock(hashtext('chronos:migrate:adopt'))`); err != nil {
		return err
	}
	defer conn.Exec(context.Background(), `SELECT pg_advisory_unlock(hashtext('chronos:migrate:adopt'))`)

	exists := func(table string) (bool, error) {
		var ok bool
		err := conn.QueryRow(ctx, `SELECT to_regclass($1) IS NOT NULL`, table).Scan(&ok)
		return ok, err
	}
	if ok, err := exists(TableName); err != nil || ok {
		return err
	}
	var head string
	source := ""
	if ok, err := exists("schema_migrations"); err != nil {
		return err
	} else if ok {
		if err := conn.QueryRow(ctx, `SELECT COALESCE(max(version), '') FROM schema_migrations`).Scan(&head); err != nil {
			return err
		}
		source = "schema_migrations"
	}
	if head == "" {
		if ok, err := exists("alembic_version"); err != nil {
			return err
		} else if ok {
			err := conn.QueryRow(ctx, `SELECT version_num FROM alembic_version LIMIT 1`).Scan(&head)
			if err != nil && !errors.Is(err, pgx.ErrNoRows) {
				return err
			}
			source = "alembic_version"
		}
	}
	if head == "" {
		return nil // fresh database: goose creates its table and applies everything
	}
	top, err := strconv.ParseInt(head, 10, 64)
	if err != nil {
		return fmt.Errorf("unrecognised %s version %q", source, head)
	}

	db := stdlib.OpenDBFromPool(pool)
	defer db.Close()
	store, err := database.NewStore(goose.DialectPostgres, TableName)
	if err != nil {
		return err
	}
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if err := store.CreateVersionTable(ctx, tx); err != nil {
		return err
	}
	if err := store.Insert(ctx, tx, database.InsertRequest{Version: 0}); err != nil {
		return err
	}
	for v := int64(1); v <= top; v++ {
		if err := store.Insert(ctx, tx, database.InsertRequest{Version: v}); err != nil {
			return err
		}
	}
	if err := tx.Commit(); err != nil {
		return err
	}
	slog.Info("adopted existing schema into goose", "source", source, "version", top)
	return nil
}
