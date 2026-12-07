"""Chaos test: run steady load against 3 workers, SIGKILL one at 10s, continue 20s."""
from __future__ import annotations

import asyncio
import collections
import contextlib
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx
import redis as sync_redis

# Allow running as `python scripts/chaos_test.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.benchmark import (
    WORDS,
    _free_port,
    _terminate_all,
    _wait_http,
    managed_redis,
)

PRE_KILL_S = 10.0
POST_KILL_S = 20.0
CONCURRENCY = 16


async def _steady_load(
    gw_url: str,
    kill_cb,
) -> dict:
    headers = {"X-API-Key": "dev-key"}
    events: list[tuple[float, str, float]] = []  # (timestamp, status_str, latency_s)
    stop_event = asyncio.Event()
    counter = 0

    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal counter
        while not stop_event.is_set():
            idx = counter
            counter += 1
            text = " ".join(random.choices(WORDS, k=16)) + f" #{idx}"
            t0 = time.perf_counter()
            try:
                r = await client.post(
                    f"{gw_url}/v1/infer",
                    json={"input": text},
                    headers=headers,
                )
                status_str = str(r.status_code)
            except httpx.HTTPError as exc:
                status_str = type(exc).__name__
            events.append((time.monotonic(), status_str, time.perf_counter() - t0))

    limits = httpx.Limits(max_connections=CONCURRENCY, max_keepalive_connections=CONCURRENCY)
    async with httpx.AsyncClient(limits=limits, timeout=15.0) as client:
        start_t = time.monotonic()
        tasks = [asyncio.create_task(worker(client)) for _ in range(CONCURRENCY)]

        await asyncio.sleep(PRE_KILL_S)
        kill_t = time.monotonic()
        kill_cb()
        print(f"Killed worker at t={kill_t - start_t:.2f}s", flush=True)

        await asyncio.sleep(POST_KILL_S)
        stop_event.set()
        await asyncio.gather(*tasks, return_exceptions=True)

    return {"start_t": start_t, "kill_t": kill_t, "events": events}


def main() -> None:
    random.seed(42)
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    with managed_redis() as redis_url:
        r_client = sync_redis.from_url(redis_url)
        r_client.flushdb()
        r_client.close()

        procs: list[subprocess.Popen] = []
        worker_procs: list[subprocess.Popen] = []
        worker_urls: list[str] = []
        base_env = os.environ.copy()
        base_env["REDIS_URL"] = redis_url

        try:
            for i in range(3):
                port = _free_port()
                w_url = f"http://127.0.0.1:{port}"
                worker_urls.append(w_url)
                env = base_env.copy()
                env.update(
                    {
                        "WORKER_ID": f"chaos-worker-{i}",
                        "ADVERTISE_URL": w_url,
                        "MODEL_BACKEND": "onnx-text",
                        "MODEL_PATH": "models/minilm",
                        "MAX_BATCH_SIZE": "16",
                        "MAX_WAIT_MS": "10",
                    }
                )
                p = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "uvicorn",
                        "--factory",
                        "inferflow.worker.app:app_factory",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--log-level",
                        "warning",
                    ],
                    env=env,
                )
                procs.append(p)
                worker_procs.append(p)

            for w_url in worker_urls:
                _wait_http(f"{w_url}/healthz")

            gw_port = _free_port()
            gw_url = f"http://127.0.0.1:{gw_port}"
            gw_env = base_env.copy()
            gw_env.update(
                {
                    "API_KEYS": "dev-key:dev",
                    "RATE_LIMIT": "1000000",
                    "RATE_WINDOW_S": "60",
                }
            )
            gw_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "--factory",
                    "inferflow.gateway.app:app_factory",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(gw_port),
                    "--log-level",
                    "warning",
                ],
                env=gw_env,
            )
            procs.append(gw_proc)

            _wait_http(f"{gw_url}/readyz")
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                resp = httpx.get(f"{gw_url}/v1/workers", headers={"X-API-Key": "dev-key"}, timeout=2.0)
                if resp.status_code == 200 and len(resp.json().get("workers", {})) == 3:
                    break
                time.sleep(0.1)

            # Quick warm-up so ONNX sessions are initialized
            with httpx.Client(timeout=10.0) as c:
                for i in range(10):
                    c.post(
                        f"{gw_url}/v1/infer",
                        json={"input": "warmup", "routing_key": f"user-{i}"},
                        headers={"X-API-Key": "dev-key"},
                    )

            def kill_one() -> None:
                worker_procs[0].kill()
                with contextlib.suppress(Exception):
                    worker_procs[0].wait(timeout=2)

            result = asyncio.run(_steady_load(gw_url, kill_one))
        finally:
            _terminate_all(procs)

    events = result["events"]
    kill_t = result["kill_t"]
    total = len(events)
    counts = collections.Counter(s for _, s, _ in events)
    ok = counts.get("200", 0)
    failed = total - ok
    failed_by_status = {k: v for k, v in sorted(counts.items()) if k != "200"}

    post_kill_errors = [t - kill_t for t, s, _ in events if s != "200" and t >= kill_t]
    recovery_s = max(post_kill_errors) if post_kill_errors else 0.0

    post_5s_lats = sorted(lat * 1000.0 for t, s, lat in events if s == "200" and 0.0 <= (t - kill_t) <= 5.0)
    post_5s_p99 = post_5s_lats[min(len(post_5s_lats) - 1, int(0.99 * len(post_5s_lats)))] if post_5s_lats else float("nan")

    # Per-second buckets relative to kill_t
    buckets: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for t, s, _ in events:
        sec = int(t - kill_t) if t >= kill_t else int(t - kill_t) - 1
        buckets[sec]["total"] += 1
        if s != "200":
            buckets[sec]["errors"] += 1

    lines = [
        "# InferFlow Chaos Test Results",
        "",
        "## Scenario",
        "",
        f"- **Setup:** 3 workers (`onnx-text`, `models/minilm`, `MAX_BATCH_SIZE=16`), 1 gateway, Redis",
        f"- **Load:** steady keyless load at concurrency {CONCURRENCY} (power-of-two-choices routing)",
        f"- **Fault:** `SIGKILL` sent to `chaos-worker-0` at `t = {PRE_KILL_S:.0f}s`; load continued for `{POST_KILL_S:.0f}s`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total requests | {total:,} |",
        f"| Successful (`200`) | {ok:,} |",
        f"| Failed requests | {failed:,} |",
        f"| Failed by status | {failed_by_status if failed_by_status else 'none'} |",
        f"| Time until error rate returned to zero | {recovery_s:.2f}s |",
        f"| p99 latency in 5s after kill | {post_5s_p99:.1f} ms |",
        "",
        "## Per-Second Timeline (Relative to `SIGKILL` at `t = 0s`)",
        "",
        "| Second (`t - t_kill`) | Requests | Errors |",
        "|---:|---:|---:|",
    ]
    for sec in sorted(buckets):
        b = buckets[sec]
        lines.append(f"| {sec:+d}s | {b['total']} | {b['errors']} |")
    lines.append("")

    md = "\n".join(lines)
    (out_dir / "chaos.md").write_text(md)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
