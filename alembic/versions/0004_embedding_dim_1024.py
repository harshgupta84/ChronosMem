"""embedding dimension 768 -> 1024 (Bedrock Titan Text Embeddings V2; Gemini also supports 1024)

Titan V2 only emits 256/512/1024 dims, so 768 cannot be kept. gemini-embedding-001 accepts
output_dimensionality=1024, so both embedding providers share this schema.

Vectors from a different model/space cannot be cast, so they are set to NULL: re-embed with
the batch loader's repair pass (core.batch.repair_embeddings) or reload. HNSW indexes are
rebuilt for the new dimension.

Revision ID: 0004
Revises: 0003
"""
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

TABLES = ("episodes", "entities", "facts")
INDEXES = {
    "idx_episodes_vec": "episodes",
    "idx_entities_vec": "entities",
    "idx_facts_vec": "facts",
}


def _retype(dim: int) -> None:
    for idx in INDEXES:
        op.execute(f"DROP INDEX IF EXISTS {idx}")
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} ALTER COLUMN embedding TYPE vector({dim}) USING NULL")
    for idx, table in INDEXES.items():
        op.execute(f"CREATE INDEX {idx} ON {table} USING hnsw (embedding vector_cosine_ops)")


def upgrade() -> None:
    _retype(1024)


def downgrade() -> None:
    _retype(768)
