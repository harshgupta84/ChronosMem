"""embedding dimension 1536 -> 768 (gemini-embedding-001 with output_dimensionality=768)

Existing embeddings (different model/space) cannot be cast, so they are set to NULL and
must be re-embedded by a backfill. HNSW indexes are rebuilt for the new dimension.

Revision ID: 0002
Revises: 0001
"""
from alembic import op

revision = "0002"
down_revision = "0001"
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
    _retype(768)


def downgrade() -> None:
    _retype(1536)
