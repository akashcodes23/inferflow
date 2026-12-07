"""Tiny async load generator. Prints throughput and latency percentiles.

  python scripts/loadtest.py --url http://localhost:8000/v1/infer --key dev-key -c 64 -n 5000
  python scripts/loadtest.py --url http://localhost:8001/infer -c 64 -n 5000      # hit a worker directly
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import random
import statistics
import time

import httpx

WORDS = "alpha beta gamma delta model latency batch queue token vector cache shard node cluster".split()


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--key", default="")
    ap.add_argument("-c", "--concurrency", type=int, default=32)
    ap.add_argument("-n", "--requests", type=int, default=2000)
    ap.add_argument("--reliability", action="store_true")
    a = ap.parse_args()

    headers = {"X-API-Key": a.key} if a.key else {}
    lat: list[float] = []
    codes: collections.Counter = collections.Counter()
    todo = iter(range(a.requests))

    async def worker(client: httpx.AsyncClient) -> None:
        for i in todo:
            text = " ".join(random.choices(WORDS, k=24)) + f" #{i}"
            body = {"input": text}
            if a.reliability:
                body["reliability"] = True
            t0 = time.perf_counter()
            try:
                r = await client.post(a.url, json=body, headers=headers)
                codes[r.status_code] += 1
            except httpx.HTTPError as exc:
                codes[type(exc).__name__] += 1
                continue
            lat.append(time.perf_counter() - t0)

    limits = httpx.Limits(max_connections=a.concurrency, max_keepalive_connections=a.concurrency)
    async with httpx.AsyncClient(limits=limits, timeout=30) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(a.concurrency)))
        wall = time.perf_counter() - t0

    lat.sort()
    pct = lambda p: lat[min(len(lat) - 1, int(p / 100 * len(lat)))] * 1000 if lat else float("nan")
    print(f"requests={a.requests} concurrency={a.concurrency} wall={wall:.2f}s")
    print(f"throughput={sum(codes[c] for c in codes if c == 200) / wall:.0f} req/s   status={dict(codes)}")
    if lat:
        print(f"latency ms: mean={statistics.mean(lat)*1000:.1f} p50={pct(50):.1f} p95={pct(95):.1f} p99={pct(99):.1f}")


if __name__ == "__main__":
    asyncio.run(main())
