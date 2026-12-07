import os
import shutil
import socket
import subprocess
import time

import pytest
import pytest_asyncio
import redis.asyncio as aioredis


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


@pytest.fixture(scope="session")
def redis_url():
    """Use REDIS_URL if set (CI service container), else spawn a throwaway redis-server."""
    if os.getenv("REDIS_URL"):
        yield os.environ["REDIS_URL"]
        return
    binary = shutil.which("redis-server")
    if not binary:
        pytest.skip("redis-server not available and REDIS_URL not set")
    port = 6390
    proc = None
    if not _port_open(port):
        proc = subprocess.Popen([binary, "--port", str(port), "--save", "", "--appendonly", "no"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            if _port_open(port):
                break
            time.sleep(0.1)
    yield f"redis://127.0.0.1:{port}/0"
    if proc:
        proc.terminate()


@pytest_asyncio.fixture
async def redis(redis_url):
    client = aioredis.from_url(redis_url, decode_responses=True)
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()
