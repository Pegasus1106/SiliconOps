"""Temporal worker: runs the investigation workflow and its activities.

    python -m siliconops.worker
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
from concurrent.futures import ThreadPoolExecutor

from temporalio.client import Client
from temporalio.worker import Worker

from siliconops.settings import settings
from siliconops.workflows import activities
from siliconops.workflows.investigation import InvestigationWorkflow

log = logging.getLogger("siliconops.worker")


async def connect() -> Client:
    st = settings()
    return await Client.connect(st.temporal_address, namespace=st.temporal_namespace)


async def run(stop: asyncio.Event | None = None) -> None:
    from siliconops import demo_scripts

    demo_scripts.register()
    client = await connect()
    with ThreadPoolExecutor(max_workers=16) as pool:
        worker = Worker(client, task_queue=settings().task_queue, workflows=[InvestigationWorkflow], activities=activities.ALL,
                        activity_executor=pool, max_concurrent_activities=12,
                        identity=f"siliconops-worker@{os.uname().nodename}:{os.getpid()}")
        log.info("worker started on %s (%s)", settings().task_queue, settings().temporal_address)
        if stop is None:
            await worker.run()
        else:
            async with worker:
                await stop.wait()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if not os.environ.get("SILICONOPS_INTERNAL_TOKEN"):
        raise SystemExit("SILICONOPS_INTERNAL_TOKEN is not set (run `siliconops admin init`)")
    stop = asyncio.Event()
    loop = asyncio.new_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    loop.run_until_complete(run(stop))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
