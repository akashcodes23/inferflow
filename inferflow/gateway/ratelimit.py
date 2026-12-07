"""Sliding-window rate limiter on Redis.

The check-and-record runs as one Lua script so it is atomic across many gateway
replicas: no two replicas can both squeeze the last slot.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import redis.asyncio as aioredis

_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if count < limit then
  redis.call('ZADD', key, now, member)
  redis.call('PEXPIRE', key, window)
  return {1, limit - count - 1, 0}
end
local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
local retry = math.ceil((tonumber(oldest[2]) + window) - now)
return {0, 0, retry}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after_s: int


class RateLimiter:
    def __init__(self, redis: aioredis.Redis, limit: int, window_s: int) -> None:
        self.redis = redis
        self.limit = limit
        self.window_ms = window_s * 1000
        self._script = redis.register_script(_LUA)

    async def check(self, client: str) -> RateLimitResult:
        now_ms = int(time.time() * 1000)
        allowed, remaining, retry_ms = await self._script(
            keys=[f"inferflow:rl:{client}"],
            args=[now_ms, self.window_ms, self.limit, f"{now_ms}-{uuid.uuid4().hex[:8]}"],
        )
        return RateLimitResult(bool(allowed), int(remaining), max(1, -(-int(retry_ms) // 1000)) if not allowed else 0)
