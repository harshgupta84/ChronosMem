from fastapi import FastAPI
from sqlalchemy import text

from chronos_mem import __version__
from chronos_mem.api.memories import router as memories_router
from chronos_mem.db.session import engine

app = FastAPI(title="ChronosMem", version=__version__)
app.include_router(memories_router)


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

