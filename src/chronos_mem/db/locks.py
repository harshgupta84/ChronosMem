"""Per-user write serialization.

Every write decision (trust gate, single-slot supersession, entity get-or-create, first
cardinality label) reads the user's current state and then writes based on it. Two
transactions for the same user doing that concurrently both see the same "current" fact and
both replace it, leaving two active values in a single slot. A transaction-scoped advisory
lock on (tenant, user) serializes these read-decide-write sections:

  * held only inside the short commit transaction, never across an LLM call
  * different users never block each other
  * released automatically at COMMIT / ROLLBACK
Under READ COMMITTED every statement after the lock sees all previously committed writes.
"""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


async def lock_user(session: AsyncSession, tenant_id: str, user_id: str) -> None:
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"),
        {"k": f"chronos:user:{tenant_id}\x1f{user_id}"},
    )
