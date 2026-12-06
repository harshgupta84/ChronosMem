"""Cold-path worker placeholder (entity alias merge, decay, profile cache)."""
import asyncio
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("chronos_mem.worker")


async def main() -> None:
    log.info("worker started (no jobs registered yet)")
    while True:
        await asyncio.sleep(3600)


if __name__ == "__main__":
    asyncio.run(main())
