-- embedding dimension 1536 -> 768 (gemini-embedding-001). Old vectors are dropped; re-embed.

-- +goose Up
DROP INDEX IF EXISTS idx_episodes_vec;
DROP INDEX IF EXISTS idx_entities_vec;
DROP INDEX IF EXISTS idx_facts_vec;
ALTER TABLE episodes ALTER COLUMN embedding TYPE vector(768) USING NULL;
ALTER TABLE entities ALTER COLUMN embedding TYPE vector(768) USING NULL;
ALTER TABLE facts ALTER COLUMN embedding TYPE vector(768) USING NULL;
CREATE INDEX idx_episodes_vec ON episodes USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_entities_vec ON entities USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_facts_vec ON facts USING hnsw (embedding vector_cosine_ops);

-- +goose Down
DROP INDEX IF EXISTS idx_episodes_vec;
DROP INDEX IF EXISTS idx_entities_vec;
DROP INDEX IF EXISTS idx_facts_vec;
ALTER TABLE episodes ALTER COLUMN embedding TYPE vector(1536) USING NULL;
ALTER TABLE entities ALTER COLUMN embedding TYPE vector(1536) USING NULL;
ALTER TABLE facts ALTER COLUMN embedding TYPE vector(1536) USING NULL;
CREATE INDEX idx_episodes_vec ON episodes USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_entities_vec ON entities USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_facts_vec ON facts USING hnsw (embedding vector_cosine_ops);
