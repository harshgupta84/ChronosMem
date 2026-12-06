"""audit action TRUST_DOWNGRADE (fact tier lowered after a higher-tier source was unlearned)

Revision ID: 0003
Revises: 0002
"""
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

BASE = ("'ADD', 'SUPERSEDE', 'CORROBORATE', 'BLOCKED_TRUST', 'BLOCKED_INJECTION', "
        "'UNLEARN', 'ROLLBACK_REACTIVATE'")


def _set(actions: str) -> None:
    op.execute("ALTER TABLE memory_audit_log DROP CONSTRAINT memory_audit_log_action_check")
    op.execute(
        "ALTER TABLE memory_audit_log ADD CONSTRAINT memory_audit_log_action_check "
        f"CHECK (action IN ({actions}))"
    )


def upgrade() -> None:
    _set(BASE + ", 'TRUST_DOWNGRADE'")


def downgrade() -> None:
    op.execute("DELETE FROM memory_audit_log WHERE action = 'TRUST_DOWNGRADE'")
    _set(BASE)
