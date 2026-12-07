"""Worker registry on Redis: workers heartbeat a key with a TTL; dead workers expire on their own."""
from __future__ import annotations

import redis.asyncio as aioredis

PREFIX = "inferflow:workers:"


class WorkerRegistry:
    def __init__(self, redis: aioredis.Redis) -> None:
        self.redis = redis

    async def register(self, worker_id: str, url: str, ttl_s: int) -> None:
        await self.redis.set(f"{PREFIX}{worker_id}", url, ex=ttl_s)

    async def deregister(self, worker_id: str) -> None:
        await self.redis.delete(f"{PREFIX}{worker_id}")

    async def live_workers(self) -> dict[str, str]:
        """Return {worker_id: url} for every worker whose heartbeat has not expired."""
        found: dict[str, str] = {}
        async for key in self.redis.scan_iter(match=f"{PREFIX}*", count=100):
            url = await self.redis.get(key)
            if url:
                found[key.removeprefix(PREFIX)] = url
        return found
