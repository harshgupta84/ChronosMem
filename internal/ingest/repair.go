package ingest

import (
	"context"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/harshgupta84/chronosmem/internal/db"
	"github.com/harshgupta84/chronosmem/internal/llm"
)

// RepairEmbeddings fills NULL embeddings left by best-effort failures (episodes and live
// facts). Idempotent; safe to run while ingest is running.
func RepairEmbeddings(ctx context.Context, pool *pgxpool.Pool, emb llm.Embedder, tenantID string, batch int) (map[string]int, error) {
	done := map[string]int{"episodes": 0, "facts": 0}
	for _, t := range []struct{ table, col, cond string }{
		{"episodes", "raw_content", "deleted_at IS NULL"},
		{"facts", "fact_text", "TRUE"},
	} {
		for {
			rows, err := pool.Query(ctx, `SELECT id::text, `+t.col+` FROM `+t.table+`
				WHERE tenant_id = $1 AND embedding IS NULL AND `+t.cond+`
				ORDER BY id LIMIT $2`, tenantID, batch)
			if err != nil {
				return done, err
			}
			type row struct{ id, text string }
			rs, err := pgx.CollectRows(rows, func(r pgx.CollectableRow) (row, error) {
				var x row
				return x, r.Scan(&x.id, &x.text)
			})
			if err != nil {
				return done, err
			}
			if len(rs) == 0 {
				break
			}
			texts := make([]string, len(rs))
			for i, r := range rs {
				texts[i] = r.text
			}
			vecs, err := emb.EmbedDocuments(ctx, texts)
			if err != nil {
				return done, err
			}
			err = pgx.BeginFunc(ctx, pool, func(tx pgx.Tx) error {
				b := &pgx.Batch{}
				for i, r := range rs {
					b.Queue(`UPDATE `+t.table+` SET embedding = $1::vector
						WHERE id = $2::uuid AND embedding IS NULL`, db.VecLiteral(vecs[i]), r.id)
				}
				return tx.SendBatch(ctx, b).Close()
			})
			if err != nil {
				return done, err
			}
			done[t.table] += len(rs)
		}
	}
	return done, nil
}
