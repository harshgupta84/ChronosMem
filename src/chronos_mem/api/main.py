from fastapi import FastAPI
from sqlalchemy import text

from chronos_mem import __version__
from chronos_mem.db.session import engine

app = FastAPI(title="ChronosMem", version=__version__)


@app.get("/v1/health")
async def health() -> dict:
    status = {"version": __version__, "db": "down", "pgvector": "missing"}
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            status["db"] = "ok"
            row = await conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'"))
            if row.first():
                status["pgvector"] = "ok"
    except Exception as exc:  # noqa: BLE001
        status["error"] = str(exc)
    status["status"] = "ok" if status["db"] == "ok" and status["pgvector"] == "ok" else "degraded"
    return status


# --------------------------------------------------------------------------- #
# Ingest
# --------------------------------------------------------------------------- #
from datetime import datetime  # noqa: E402

from fastapi import Depends  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from chronos_mem.core.ingest import IngestRequest, ingest_episode  # noqa: E402
from chronos_mem.core.llm import get_llm  # noqa: E402
from chronos_mem.db.session import get_session  # noqa: E402


class EpisodeIn(BaseModel):
    tenant_id: str
    user_id: str
    agent_id: str
    source_type: str
    raw_content: str = Field(min_length=1)
    occurred_at: datetime  # must be tz-aware
    visibility: str = "shared_user"
    source_uri: str | None = None
    # NOTE: no trust_tier field on purpose; tier comes from source_type + credentials.


@app.post("/v1/episodes")
async def post_episode(body: EpisodeIn, session: AsyncSession = Depends(get_session)) -> dict:
    # TODO(auth): derive caller_max_tier from the API key; default ceiling is VERIFIED_SYSTEM.
    res = await ingest_episode(
        session, IngestRequest(**body.model_dump()), get_llm()
    )
    return {
        "episode_id": res.episode_id,
        "trust_tier": res.trust_tier,
        "injection_flags": res.injection_flags,
        "extraction": res.extraction,
        "error": res.error,
        "outcomes": [o.__dict__ for o in res.outcomes],
    }
