// Command chronosctl is the admin CLI:
//
//	chronosctl migrate
//	chronosctl apikey create --tenant T --agent A [--user U] [--max-tier 40] [--scopes read,write,delete] [--name N]
//	chronosctl apikey list [--tenant T]
//	chronosctl apikey revoke <id-or-prefix>
//	chronosctl load --file data.jsonl [--state run.state.jsonl] [--users-parallel 4] [--keep-order] [--max-tier 40]
//	chronosctl repair --tenant T
//	chronosctl jobs
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"text/tabwriter"

	"github.com/harshgupta84/chronosmem/internal/app"
	"github.com/harshgupta84/chronosmem/internal/auth"
	"github.com/harshgupta84/chronosmem/internal/batch"
	"github.com/harshgupta84/chronosmem/internal/config"
	"github.com/harshgupta84/chronosmem/internal/db"
	"github.com/harshgupta84/chronosmem/internal/ingest"
	"github.com/harshgupta84/chronosmem/internal/jobs"
	"github.com/harshgupta84/chronosmem/internal/migrate"
	"github.com/harshgupta84/chronosmem/internal/trust"
)

func usage() {
	fmt.Fprintln(os.Stderr, `usage: chronosctl <command> [flags]

commands:
  migrate [up]                 apply pending schema migrations (goose)
  migrate down [--to N]        roll back one migration, or down to version N
  migrate status               list migrations and whether each is applied
  apikey create|list|revoke    manage API keys
  load                         bulk-load a JSONL file (benchmarks, backfills)
  repair                       fill missing embeddings for a tenant
  jobs                         show job queue counts`)
	os.Exit(2)
}

func main() {
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelWarn})))
	if len(os.Args) < 2 {
		usage()
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	s := config.Load()
	var err error
	switch os.Args[1] {
	case "migrate":
		err = cmdMigrate(ctx, s, os.Args[2:])
	case "apikey":
		err = cmdAPIKey(ctx, s, os.Args[2:])
	case "load":
		err = cmdLoad(ctx, s, os.Args[2:])
	case "repair":
		err = cmdRepair(ctx, s, os.Args[2:])
	case "jobs":
		err = cmdJobs(ctx, s)
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func cmdMigrate(ctx context.Context, s config.Settings, args []string) error {
	sub := "up"
	if len(args) > 0 {
		sub, args = args[0], args[1:]
	}
	pool, err := db.Open(ctx, s.DatabaseURL)
	if err != nil {
		return err
	}
	defer pool.Close()
	switch sub {
	case "up":
		done, err := migrate.Up(ctx, pool)
		for _, m := range done {
			fmt.Println("applied", m)
		}
		if err == nil && len(done) == 0 {
			fmt.Println("schema is up to date")
		}
		return err
	case "down":
		fs := flag.NewFlagSet("migrate down", flag.ExitOnError)
		to := fs.Int64("to", -1, "roll back to this version (0 = everything); default: one step")
		_ = fs.Parse(args)
		var done []string
		if *to >= 0 {
			done, err = migrate.DownTo(ctx, pool, *to)
		} else {
			done, err = migrate.Down(ctx, pool)
		}
		for _, m := range done {
			fmt.Println("rolled back", m)
		}
		if err == nil && len(done) == 0 {
			fmt.Println("nothing to roll back")
		}
		return err
	case "status":
		st, err := migrate.Status(ctx, pool)
		if err != nil {
			return err
		}
		for _, m := range st {
			at := "pending"
			if !m.AppliedAt.IsZero() {
				at = "applied " + m.AppliedAt.Format("2006-01-02 15:04:05")
			}
			fmt.Printf("%-40s %s\n", m.Source.Path, at)
		}
		return nil
	default:
		usage()
		return nil
	}
}

func cmdAPIKey(ctx context.Context, s config.Settings, args []string) error {
	if len(args) < 1 {
		usage()
	}
	pool, err := db.Open(ctx, s.DatabaseURL)
	if err != nil {
		return err
	}
	defer pool.Close()
	switch args[0] {
	case "create":
		fs := flag.NewFlagSet("apikey create", flag.ExitOnError)
		tenant := fs.String("tenant", "", "tenant id (required)")
		agent := fs.String("agent", "", "agent id (required)")
		user := fs.String("user", "", "pin the key to one end user (optional)")
		tier := fs.Int("max-tier", int(trust.VerifiedUser), "highest trust tier this caller may write (10-50)")
		scopes := fs.String("scopes", "read,write", "comma-separated: read, write, delete, admin")
		name := fs.String("name", "", "label")
		_ = fs.Parse(args[1:])
		key, id, err := auth.Create(ctx, pool, auth.NewKey{Name: *name, TenantID: *tenant, AgentID: *agent,
			UserID: *user, MaxTier: trust.Tier(*tier), Scopes: strings.Split(*scopes, ",")})
		if err != nil {
			return err
		}
		fmt.Printf("id:  %s\nkey: %s\n(store the key now; it is not shown again)\n", id, key)
	case "list":
		fs := flag.NewFlagSet("apikey list", flag.ExitOnError)
		tenant := fs.String("tenant", "", "only this tenant")
		_ = fs.Parse(args[1:])
		keys, err := auth.List(ctx, pool, *tenant)
		if err != nil {
			return err
		}
		tw := tabwriter.NewWriter(os.Stdout, 0, 4, 2, ' ', 0)
		fmt.Fprintln(tw, "ID\tPREFIX\tNAME\tTENANT\tAGENT\tUSER\tTIER\tSCOPES\tREVOKED")
		for _, k := range keys {
			user, revoked := "*", ""
			if k.UserID != nil {
				user = *k.UserID
			}
			if k.RevokedAt != nil {
				revoked = k.RevokedAt.Format("2006-01-02")
			}
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%d\t%s\t%s\n", k.ID, k.Prefix, k.Name, k.TenantID,
				k.AgentID, user, k.MaxTier, strings.Join(k.Scopes, ","), revoked)
		}
		return tw.Flush()
	case "revoke":
		if len(args) < 2 {
			usage()
		}
		n, err := auth.Revoke(ctx, pool, args[1])
		if err != nil {
			return err
		}
		fmt.Printf("revoked %d key(s)\n", n)
	default:
		usage()
	}
	return nil
}

func cmdLoad(ctx context.Context, s config.Settings, args []string) error {
	fs := flag.NewFlagSet("load", flag.ExitOnError)
	file := fs.String("file", "", "JSONL input (required)")
	state := fs.String("state", "", "resumable state file (default: <file>.state.jsonl)")
	users := fs.Int("users-parallel", 4, "users ingested concurrently")
	keep := fs.Bool("keep-order", false, "keep file order instead of sorting each user by time")
	tier := fs.Int("max-tier", int(trust.VerifiedUser), "caller trust ceiling for the loaded data")
	progress := fs.Int("progress-every", 25, "log progress every N units")
	_ = fs.Parse(args)
	if *file == "" {
		return fmt.Errorf("--file is required")
	}
	if *state == "" {
		*state = *file + ".state.jsonl"
	}
	a, err := app.New(ctx, s)
	if err != nil {
		return err
	}
	defer a.Close()
	if a.LLM == nil {
		return fmt.Errorf("no LLM configured (set GEMINI_API_KEY or LLM_PROVIDER=bedrock)")
	}
	records, err := batch.ReadJSONL(*file)
	if err != nil {
		return err
	}
	st, err := batch.OpenState(*state)
	if err != nil {
		return err
	}
	defer st.Close()
	// Bulk loads do not enqueue per-episode jobs; repair runs inline at the end.
	p := *a.Ingest
	p.After = nil
	rep, err := batch.Load(ctx, &p, records, st, batch.Options{
		UsersParallel: *users, KeepOrder: *keep, ProgressEvery: *progress, CallerMaxTier: trust.Tier(*tier),
		Repair: func(ctx context.Context, t string) (map[string]int, error) {
			return ingest.RepairEmbeddings(ctx, a.Pool, a.LLM, t, 100)
		},
	})
	if rep != nil {
		b, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Println(string(b))
	}
	return err
}

func cmdRepair(ctx context.Context, s config.Settings, args []string) error {
	fs := flag.NewFlagSet("repair", flag.ExitOnError)
	tenant := fs.String("tenant", "", "tenant id (required)")
	_ = fs.Parse(args)
	if *tenant == "" {
		return fmt.Errorf("--tenant is required")
	}
	a, err := app.New(ctx, s)
	if err != nil {
		return err
	}
	defer a.Close()
	if a.LLM == nil {
		return fmt.Errorf("no LLM configured")
	}
	done, err := ingest.RepairEmbeddings(ctx, a.Pool, a.LLM, *tenant, 100)
	fmt.Printf("repaired episodes=%d facts=%d\n", done["episodes"], done["facts"])
	return err
}

func cmdJobs(ctx context.Context, s config.Settings) error {
	pool, err := db.Open(ctx, s.DatabaseURL)
	if err != nil {
		return err
	}
	defer pool.Close()
	st, err := jobs.Stats(ctx, pool)
	if err != nil {
		return err
	}
	for _, k := range []string{"pending", "running", "done", "failed"} {
		fmt.Printf("%-8s %d\n", k, st[k])
	}
	return nil
}
