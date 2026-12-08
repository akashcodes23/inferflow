"""Benchmark InferFlow (onnx-text) across MAX_BATCH_SIZE x worker count matrix."""
from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import json
import os
import platform
import random
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
import redis as sync_redis

WORDS = "alpha beta gamma delta model latency batch queue token vector cache shard node cluster".split()
BATCH_SIZES = [1, 16]
WORKER_COUNTS = [1, 2, 4]
CONCURRENCY = 64
WARMUP_REQUESTS = 500
MEASURE_REQUESTS = 5000
REPETITIONS = 3


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _cpu_model() -> str:
    if platform.system() == "Darwin":
        with contextlib.suppress(Exception):
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if out:
                return out
    elif platform.system() == "Linux":
        with contextlib.suppress(Exception):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _system_info() -> dict:
    return {
        "cpu_model": _cpu_model(),
        "cpu_cores": os.cpu_count(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "model_backend": "onnx-text",
        "model_path": "models/minilm",
        "concurrency": CONCURRENCY,
        "warmup_requests": WARMUP_REQUESTS,
        "measure_requests": MEASURE_REQUESTS,
        "repetitions": REPETITIONS,
    }


@contextlib.contextmanager
def managed_redis():
    if os.getenv("REDIS_URL"):
        yield os.environ["REDIS_URL"]
        return
    binary = shutil.which("redis-server")
    if not binary:
        raise RuntimeError("redis-server not found in PATH and REDIS_URL not set")
    port = _free_port()
    proc = subprocess.Popen(
        [binary, "--port", str(port), "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(50):
            if _port_open(port):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("redis-server failed to start")
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)


def _wait_http(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url, timeout=1.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for {url}")


def _terminate_all(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        if p.poll() is None:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


def _parse_worker_metrics(metrics_text: str) -> dict[str, float]:
    stats = {
        "batch_sum": 0.0,
        "batch_count": 0.0,
        "busy_s": 0.0,
        "flush_full": 0.0,
        "flush_deadline": 0.0,
    }
    for line in metrics_text.splitlines():
        if line.startswith("inferflow_worker_batch_size_sum "):
            stats["batch_sum"] = float(line.split()[-1])
        elif line.startswith("inferflow_worker_batch_size_count "):
            stats["batch_count"] = float(line.split()[-1])
        elif line.startswith("inferflow_worker_model_busy_seconds_total "):
            stats["busy_s"] = float(line.split()[-1])
        elif line.startswith('inferflow_worker_batch_flushes_total{reason="full"} '):
            stats["flush_full"] = float(line.split()[-1])
        elif line.startswith('inferflow_worker_batch_flushes_total{reason="deadline"} '):
            stats["flush_deadline"] = float(line.split()[-1])
    return stats


def _parse_batch_stats(metrics_text: str) -> tuple[float, float]:
    s = _parse_worker_metrics(metrics_text)
    return s["batch_sum"], s["batch_count"]


async def _run_load(
    url: str,
    api_key: str,
    n_requests: int,
    concurrency: int,
    routing_keys: int = 0,
) -> dict:
    headers = {"X-API-Key": api_key}
    latencies: list[float] = []
    codes: collections.Counter = collections.Counter()
    todo = iter(range(n_requests))

    async def worker(client: httpx.AsyncClient) -> None:
        for i in todo:
            text = " ".join(random.choices(WORDS, k=24)) + f" #{i}"
            body: dict = {"input": text}
            if routing_keys > 0:
                body["routing_key"] = f"key-{i % routing_keys}"
            t0 = time.perf_counter()
            try:
                r = await client.post(url, json=body, headers=headers)
                codes[str(r.status_code)] += 1
            except httpx.HTTPError as exc:
                codes[type(exc).__name__] += 1
                continue
            if r.status_code == 200:
                latencies.append(time.perf_counter() - t0)

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits, timeout=30.0) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
        wall = time.perf_counter() - t0

    latencies.sort()

    def pct(p: float) -> float:
        if not latencies:
            return float("nan")
        idx = min(len(latencies) - 1, int(p / 100.0 * len(latencies)))
        return latencies[idx] * 1000.0

    ok_count = codes.get("200", 0)
    return {
        "wall_s": wall,
        "ok_count": ok_count,
        "status_codes": dict(codes),
        "throughput_rps": ok_count / wall if wall > 0 else 0.0,
        "p50_ms": pct(50),
        "p95_ms": pct(95),
        "p99_ms": pct(99),
    }


def _run_single(
    redis_url: str,
    max_batch_size: int,
    num_workers: int,
    routing_keys: int = 0,
    ort_threads: int | None = None,
    max_wait_ms: int = 10,
    concurrency: int = CONCURRENCY,
) -> dict:
    r_client = sync_redis.from_url(redis_url)
    r_client.flushdb()
    r_client.close()

    procs: list[subprocess.Popen] = []
    worker_urls: list[str] = []
    base_env = os.environ.copy()
    base_env["REDIS_URL"] = redis_url

    try:
        for i in range(num_workers):
            port = _free_port()
            w_url = f"http://127.0.0.1:{port}"
            worker_urls.append(w_url)
            env = base_env.copy()
            env.update(
                {
                    "WORKER_ID": f"bench-worker-{i}",
                    "ADVERTISE_URL": w_url,
                    "MODEL_BACKEND": "onnx-text",
                    "MODEL_PATH": "models/minilm",
                    "MAX_BATCH_SIZE": str(max_batch_size),
                    "MAX_WAIT_MS": str(max_wait_ms),
                }
            )
            if ort_threads is not None:
                env["ORT_INTRA_OP_THREADS"] = str(ort_threads)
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
                "--workers",
                "2",
                "--log-level",
                "warning",
            ],
            env=gw_env,
        )
        procs.append(gw_proc)

        _wait_http(f"{gw_url}/readyz")
        # Ensure all N workers are visible in Redis
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            resp = httpx.get(f"{gw_url}/v1/workers", headers={"X-API-Key": "dev-key"}, timeout=2.0)
            if resp.status_code == 200 and len(resp.json().get("workers", {})) == num_workers:
                break
            time.sleep(0.1)

        # Warm-up
        asyncio.run(_run_load(f"{gw_url}/v1/infer", "dev-key", WARMUP_REQUESTS, concurrency, routing_keys))

        before = [_parse_worker_metrics(httpx.get(f"{u}/metrics", timeout=2.0).text) for u in worker_urls]
        stats = asyncio.run(_run_load(f"{gw_url}/v1/infer", "dev-key", MEASURE_REQUESTS, concurrency, routing_keys))
        after = [_parse_worker_metrics(httpx.get(f"{u}/metrics", timeout=2.0).text) for u in worker_urls]

        total_items = sum(a["batch_sum"] - b["batch_sum"] for a, b in zip(after, before))
        total_batches = sum(a["batch_count"] - b["batch_count"] for a, b in zip(after, before))
        total_busy_s = sum(a["busy_s"] - b["busy_s"] for a, b in zip(after, before))
        total_full = sum(a["flush_full"] - b["flush_full"] for a, b in zip(after, before))
        total_deadline = sum(a["flush_deadline"] - b["flush_deadline"] for a, b in zip(after, before))
        wall_s = stats["wall_s"]
        stats["mean_batch_size"] = total_items / total_batches if total_batches > 0 else 0.0
        stats["model_busy_s"] = total_busy_s
        stats["model_idle_fraction"] = max(0.0, 1.0 - (total_busy_s / wall_s)) if wall_s > 0 else 0.0
        stats["flush_full"] = total_full
        stats["flush_deadline"] = total_deadline
        stats["deadline_share"] = total_deadline / (total_deadline + total_full) if (total_deadline + total_full) > 0 else 0.0
        return stats
    finally:
        _terminate_all(procs)


def _render_table(cells: list[dict], show_threads: bool = False) -> list[str]:
    if show_threads:
        lines = [
            "| `MAX_BATCH_SIZE` | Workers | `ORT_INTRA_OP_THREADS` | Throughput (req/s) [min–max] | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        lines = [
            "| `MAX_BATCH_SIZE` | Workers | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    for c in cells:
        m = c["median"]
        if show_threads:
            mn, mx = c.get("min", {}), c.get("max", {})
            tp_range = f"{m['throughput_rps']:.1f} [{mn['throughput_rps']:.1f}–{mx['throughput_rps']:.1f}]" if mn else f"{m['throughput_rps']:.1f}"
            lines.append(
                f"| {c['max_batch_size']} | {c['workers']} | {c.get('ort_intra_op_threads', '-')} | "
                f"{tp_range} | {m['p50_ms']:.1f} | {m['p95_ms']:.1f} | "
                f"{m['p99_ms']:.1f} | {m['mean_batch_size']:.2f} |"
            )
        else:
            lines.append(
                f"| {c['max_batch_size']} | {c['workers']} | {m['throughput_rps']:.1f} | "
                f"{m['p50_ms']:.1f} | {m['p95_ms']:.1f} | {m['p99_ms']:.1f} | {m['mean_batch_size']:.2f} |"
            )
    return lines


def _render_markdown(sys_info: dict, variants: dict[str, list[dict]]) -> str:
    lines = [
        "# InferFlow Benchmarks (`onnx-text` / `all-MiniLM-L6-v2`)",
        "",
        "## Environment",
        "",
        f"- **CPU:** {sys_info['cpu_model']} ({sys_info['cpu_cores']} cores)",
        f"- **OS:** {sys_info['os']}",
        f"- **Python:** {sys_info['python_version']}",
        f"- **Model:** `{sys_info['model_backend']}` (`{sys_info['model_path']}`)",
        "- **Gateway:** 2 uvicorn workers",
        f"- **Workload:** {sys_info['measure_requests']:,} requests @ concurrency {sys_info['concurrency']} "
        f"(after {sys_info['warmup_requests']:,} warm-up requests), median of {sys_info['repetitions']} runs",
        "",
    ]
    if "keyless" in variants:
        lines += [
            "## Keyless Routing (Power-of-Two-Choices, Median of 3 Runs)",
            "",
            *_render_table(variants["keyless"]),
            "",
        ]
    if "64_keys" in variants:
        lines += [
            "## 64 Distinct `routing_key`s (Consistent Hashing, Unpinned Threads, Median of 3 Runs)",
            "",
            *_render_table(variants["64_keys"]),
            "",
        ]
    if "pinned_64_keys" in variants:
        lines += [
            "## 64 Distinct `routing_key`s (Thread-Pinned: `ORT_INTRA_OP_THREADS = floor(6 / W)`, Median of 3 Runs)",
            "",
            *_render_table(variants["pinned_64_keys"], show_threads=True),
            "",
        ]
    return "\n".join(lines)


def _run_matrix(
    redis_url: str,
    variant_name: str,
    routing_keys: int,
    cores_for_workers: int | None = None,
    worker_counts: list[int] | None = None,
    repetitions: int = REPETITIONS,
    interleaved: bool = False,
) -> list[dict]:
    w_counts = worker_counts or WORKER_COUNTS
    configs = [(bs, nw) for bs in BATCH_SIZES for nw in w_counts]
    runs_by_cfg: dict[tuple[int, int], list[dict]] = {cfg: [] for cfg in configs}

    if interleaved:
        for rep in range(1, repetitions + 1):
            shift = (rep - 1) % len(configs)
            order = configs[shift:] + configs[:shift]
            for max_batch_size, num_workers in order:
                ort_threads = max(1, cores_for_workers // num_workers) if cores_for_workers else None
                t_label = f", threads={ort_threads}" if ort_threads is not None else ""
                print(
                    f"[{variant_name}] Running MAX_BATCH_SIZE={max_batch_size}, workers={num_workers}"
                    f"{t_label} (rep {rep}/{repetitions})...",
                    flush=True,
                )
                res = _run_single(redis_url, max_batch_size, num_workers, routing_keys, ort_threads)
                print(
                    f"  -> {res['throughput_rps']:.1f} req/s | "
                    f"p50={res['p50_ms']:.1f}ms p95={res['p95_ms']:.1f}ms p99={res['p99_ms']:.1f}ms | "
                    f"mean_batch={res['mean_batch_size']:.2f} | codes={res['status_codes']}",
                    flush=True,
                )
                runs_by_cfg[(max_batch_size, num_workers)].append(res)
    else:
        for max_batch_size, num_workers in configs:
            ort_threads = max(1, cores_for_workers // num_workers) if cores_for_workers else None
            for rep in range(1, repetitions + 1):
                t_label = f", threads={ort_threads}" if ort_threads is not None else ""
                print(
                    f"[{variant_name}] Running MAX_BATCH_SIZE={max_batch_size}, workers={num_workers}"
                    f"{t_label} (rep {rep}/{repetitions})...",
                    flush=True,
                )
                res = _run_single(redis_url, max_batch_size, num_workers, routing_keys, ort_threads)
                print(
                    f"  -> {res['throughput_rps']:.1f} req/s | "
                    f"p50={res['p50_ms']:.1f}ms p95={res['p95_ms']:.1f}ms p99={res['p99_ms']:.1f}ms | "
                    f"mean_batch={res['mean_batch_size']:.2f} | codes={res['status_codes']}",
                    flush=True,
                )
                runs_by_cfg[(max_batch_size, num_workers)].append(res)

    cells: list[dict] = []
    metrics_keys = ["throughput_rps", "p50_ms", "p95_ms", "p99_ms", "mean_batch_size"]
    for max_batch_size, num_workers in configs:
        runs = runs_by_cfg[(max_batch_size, num_workers)]
        ort_threads = max(1, cores_for_workers // num_workers) if cores_for_workers else None
        cell: dict = {
            "max_batch_size": max_batch_size,
            "workers": num_workers,
            "median": {k: statistics.median(r[k] for r in runs) for k in metrics_keys},
            "min": {k: min(r[k] for r in runs) for k in metrics_keys},
            "max": {k: max(r[k] for r in runs) for k in metrics_keys},
            "runs": runs,
        }
        if ort_threads is not None:
            cell["ort_intra_op_threads"] = ort_threads
        cells.append(cell)
    return cells


def _run_wait_sweep(redis_url: str, sys_info: dict) -> None:
    configs = [
        (1, 10),
        (16, 0),
        (16, 1),
        (16, 2),
        (16, 5),
        (16, 10),
    ]
    sweep_plan = [(64, 5), (16, 3), (256, 3)]
    results_by_conc: dict[str, list[dict]] = {}

    for conc, reps in sweep_plan:
        runs_by_cfg: dict[tuple[int, int], list[dict]] = {cfg: [] for cfg in configs}
        for rep in range(1, reps + 1):
            shift = (rep - 1) % len(configs)
            order = configs[shift:] + configs[:shift]
            for max_bs, wait_ms in order:
                print(
                    f"[wait_sweep c={conc}] Running MAX_BATCH_SIZE={max_bs}, MAX_WAIT_MS={wait_ms} "
                    f"(rep {rep}/{reps})...",
                    flush=True,
                )
                res = _run_single(
                    redis_url,
                    max_batch_size=max_bs,
                    num_workers=1,
                    routing_keys=64,
                    ort_threads=6,
                    max_wait_ms=wait_ms,
                    concurrency=conc,
                )
                print(
                    f"  -> {res['throughput_rps']:.1f} req/s | p50={res['p50_ms']:.1f}ms "
                    f"p99={res['p99_ms']:.1f}ms | batch={res['mean_batch_size']:.2f} | "
                    f"idle={res['model_idle_fraction']:.3f} | "
                    f"flushes(d/f)={int(res['flush_deadline'])}/{int(res['flush_full'])}",
                    flush=True,
                )
                runs_by_cfg[(max_bs, wait_ms)].append(res)

        metrics_keys = [
            "throughput_rps",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "mean_batch_size",
            "model_idle_fraction",
            "flush_deadline",
            "flush_full",
            "deadline_share",
        ]
        cells = []
        for max_bs, wait_ms in configs:
            runs = runs_by_cfg[(max_bs, wait_ms)]
            cells.append(
                {
                    "max_batch_size": max_bs,
                    "max_wait_ms": wait_ms,
                    "median": {k: statistics.median(r[k] for r in runs) for k in metrics_keys},
                    "min": {k: min(r[k] for r in runs) for k in metrics_keys},
                    "max": {k: max(r[k] for r in runs) for k in metrics_keys},
                    "runs": runs,
                }
            )
        results_by_conc[str(conc)] = cells

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"system": sys_info, "concurrency_sweeps": results_by_conc}
    (out_dir / "wait_sweep.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# `MAX_WAIT_MS` Sweep (`W=1`, `ORT_INTRA_OP_THREADS=6`, `64` `routing_key`s)",
        "",
        f"- **CPU:** {sys_info['cpu_model']} ({sys_info['cpu_cores']} cores)",
        f"- **OS:** {sys_info['os']}",
        f"- **Python:** {sys_info['python_version']}",
        f"- **Workload:** {MEASURE_REQUESTS:,} requests after {WARMUP_REQUESTS:,} warm-up (interleaved)",
        "",
    ]
    for conc, reps in sweep_plan:
        lines += [
            f"## Concurrency {conc} (Median of {reps} Interleaved Runs)",
            "",
            "| `MAX_BATCH_SIZE` | `MAX_WAIT_MS` | Throughput (req/s) `[min–max]` | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch | Idle Frac | Deadline:Full (Ratio) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for c in results_by_conc[str(conc)]:
            m, mn, mx = c["median"], c["min"], c["max"]
            d_cnt, f_cnt = int(m["flush_deadline"]), int(m["flush_full"])
            ratio = f"{d_cnt / f_cnt:.2f}" if f_cnt > 0 else "inf"
            lines.append(
                f"| {c['max_batch_size']} | {c['max_wait_ms']} | "
                f"{m['throughput_rps']:.1f} [{mn['throughput_rps']:.1f}–{mx['throughput_rps']:.1f}] | "
                f"{m['p50_ms']:.1f} | {m['p95_ms']:.1f} | {m['p99_ms']:.1f} | "
                f"{m['mean_batch_size']:.2f} | {m['model_idle_fraction']:.3f} | "
                f"{d_cnt}:{f_cnt} ({ratio}) |"
            )
        lines.append("")

    md = "\n".join(lines)
    (out_dir / "wait_sweep.md").write_text(md)
    print("\n" + md, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinned-only", action="store_true", help="Only run thread-pinned 64-key matrix and merge into results")
    parser.add_argument("--replace-w3", action="store_true", help="Run only W=3/threads=2 and replace W=4 in pinned_64_keys")
    parser.add_argument("--wait-sweep", action="store_true", help="Run MAX_WAIT_MS sweep at concurrency 64, 16, and 256")
    parser.add_argument("--cores-for-workers", type=int, default=6)
    args = parser.parse_args()

    random.seed(42)
    sys_info = _system_info()
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmarks.json"

    if args.wait_sweep:
        with managed_redis() as redis_url:
            _run_wait_sweep(redis_url, sys_info)
        return

    variants: dict[str, list[dict]] = {}
    if (args.pinned_only or args.replace_w3) and json_path.is_file():
        existing = json.loads(json_path.read_text())
        variants = existing.get("variants", {})

    with managed_redis() as redis_url:
        if args.replace_w3:
            w3_cells = _run_matrix(
                redis_url,
                "pinned_64_keys",
                64,
                cores_for_workers=args.cores_for_workers,
                worker_counts=[3],
            )
            w3_by_bs = {c["max_batch_size"]: c for c in w3_cells}
            existing_pinned = [c for c in variants.get("pinned_64_keys", []) if c["workers"] != 4]
            updated = []
            for bs in BATCH_SIZES:
                for c in existing_pinned:
                    if c["max_batch_size"] == bs and c["workers"] != 3:
                        updated.append(c)
                updated.append(w3_by_bs[bs])
            variants["pinned_64_keys"] = updated
        else:
            if not args.pinned_only:
                variants["keyless"] = _run_matrix(redis_url, "keyless", 0)
                variants["64_keys"] = _run_matrix(redis_url, "64_keys", 64)
            variants["pinned_64_keys"] = _run_matrix(
                redis_url,
                "pinned_64_keys",
                64,
                cores_for_workers=args.cores_for_workers,
                worker_counts=[1, 2, 3],
                repetitions=5,
                interleaved=True,
            )

    payload = {"system": sys_info, "variants": variants}
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    md = _render_markdown(sys_info, variants)
    (out_dir / "benchmarks.md").write_text(md)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
