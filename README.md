# InferFlow

[![CI](https://github.com/akashcodes23/inferflow/actions/workflows/ci.yml/badge.svg)](https://github.com/akashcodes23/inferflow/actions/workflows/ci.yml)

A small, production-shaped **ML/LLM inference serving platform**: an authenticated, rate-limited API gateway in front of a pool of batching inference workers, with optional **reliability scoring of model output via [HalluciSense](https://github.com/akashcodes23/HalluciSense)**.

```
                     ┌──────────────────────────── Gateway (FastAPI) ────────────────────────────┐
 client ──X-API-Key─▶│ auth ─▶ Redis sliding-window rate limit ─▶ consistent-hash router ─▶ worker │
                     │                                                    │ failover to next node  │
                     │                         HalluciSense scorer ◀──────┘ (timeout + breaker)    │
                     └────────────────────────────────────────────────────────────────────────────┘
                                         │ heartbeat registry (Redis TTL keys)
              ┌──────────────────────────┴──────────────────────────┐
         Worker 1 … N: asyncio queue ─▶ dynamic batcher ─▶ model (hash-embed │ mock-llm │ ONNX │ yours)
```

## Features

| Area | What it does |
|---|---|
| **Dynamic batching** | Requests queue up and run as one batch when it is full (`MAX_BATCH_SIZE`) *or* the oldest request has waited `MAX_WAIT_MS`. Bounded queue gives HTTP 503 backpressure. |
| **Rate limiting** | Per-client sliding window in Redis, executed as a single Lua script so it is atomic across gateway replicas. Returns `429` + `Retry-After`. |
| **Routing** | Power-of-two-choices (fewer in-flight requests) when `routing_key` is omitted; consistent-hash ring with virtual nodes when `routing_key` is supplied (sticky sessions). One automatic failover to the second candidate. |
| **Service discovery** | Workers heartbeat a TTL key in Redis; dead workers expire on their own. The gateway caches membership (`REGISTRY_REFRESH_S`) instead of scanning Redis per request. |
| **Reliability scoring** | `"reliability": true` scores a text response with HalluciSense. Hard timeout plus circuit breaker; if the scorer is down the inference result is still returned, marked `unavailable`. |
| **Observability** | Prometheus metrics on both services: request counts and latency, batch-size histogram, queue depth and wait, scorer latency and H-Score distribution. |
| **Ops** | Docker image, docker-compose (with Prometheus), Kubernetes manifests (probes, resource limits, HPA), GitHub Actions CI (tests against a Redis service, image build/push to GHCR, manifest validation). |

## Quick start

```bash
# 1. tests (spawns a local Redis if REDIS_URL is not set and redis is installed)
pip install -r requirements-dev.txt && pytest -v

# 2. export the MiniLM ONNX model (model files are not committed) and start the stack (redis + 2 onnx-text workers + gateway + prometheus)
python scripts/export_model.py
docker compose up --build
curl -s -X POST localhost:8000/v1/infer -H 'X-API-Key: dev-key' -H 'content-type: application/json' \
     -d '{"input": "hello world"}'

# (optional: run without exporting a model by using the built-in hash-embed backend)
MODEL_BACKEND=hash-embed docker compose up --build

# 3. text model + reliability scoring
MODEL_BACKEND=mock-llm HALLUCISENSE_URL=https://<your-hallucisense-host> docker compose up --build
curl -s -X POST localhost:8000/v1/infer -H 'X-API-Key: dev-key' -H 'content-type: application/json' \
     -d '{"input": "What is the capital of France?", "reliability": true}'
```

Prometheus UI: http://localhost:9090 · Gateway metrics: `/metrics` · Health: `/healthz`, `/readyz`.

## API

`POST /v1/infer` (header `X-API-Key`)

```json
{ "input": "text", "routing_key": "optional-sticky-key", "reliability": false }
```

```json
{ "worker_id": "worker1", "model": "mock-llm",
  "result": { "text": "Echo: ..." },
  "reliability": { "status": "ok", "h_score": 0.87 } }
```

`GET /v1/workers` lists live workers. Status codes: `401` bad key, `429` rate limited, `502` upstream failed, `503` no workers or queue full.

## Plugging in a model

Set `MODEL_BACKEND` to `hash-embed` (default in `WorkerConfig`), `mock-llm`, `onnx` (plus `MODEL_PATH`; input `float32 [batch, dim]`), `onnx-text` (default in `docker-compose.yml`), or `package.module:ClassName` for any class with `name` and `predict(list[str]) -> list[dict]`. Models are batch-first, so a real model gets the batching gain for free.

For `onnx-text`, `MODEL_PATH` points to a directory containing `model.onnx` and `tokenizer.json` (e.g. `models/minilm`):

```bash
python scripts/export_model.py   # exports sentence-transformers/all-MiniLM-L6-v2 to models/minilm/
python scripts/parity_check.py   # verifies ONNX vs PyTorch cosine similarity (> 0.99)
```

Worker dependencies (`onnxruntime`, `tokenizers`, `numpy`) live in `requirements-worker.txt` and are installed in the worker image via `--build-arg INSTALL_WORKER_DEPS=true` so the gateway image stays minimal.

## Configuration

Gateway: `REDIS_URL`, `API_KEYS` (`key:name,...`), `WORKER_AUTH_TOKEN`, `RATE_LIMIT`, `RATE_WINDOW_S`, `UPSTREAM_TIMEOUT_S`, `VIRTUAL_NODES`, `REGISTRY_REFRESH_S`, `HALLUCISENSE_URL`, `HALLUCISENSE_PATH`, `HALLUCISENSE_API_KEY`, `SCORER_TIMEOUT_S`, `SCORER_BREAKER_THRESHOLD`, `SCORER_BREAKER_COOLDOWN_S`.

Worker: `REDIS_URL`, `WORKER_ID`, `ADVERTISE_URL`, `WORKER_AUTH_TOKEN`, `MODEL_BACKEND`, `MODEL_PATH`, `ORT_INTRA_OP_THREADS`, `MAX_BATCH_SIZE`, `MAX_WAIT_MS`, `MAX_QUEUE_SIZE`, `HEARTBEAT_INTERVAL_S`, `HEARTBEAT_TTL_S`.

## Deployment

Production topology splits stateless API routing from long-lived inference workers:
- **Gateway (Vercel):** FastAPI app via `api/index.py` (`inferflow.gateway.app:app`).
- **State / Registry (Upstash Redis):** TLS Redis (`rediss://...`) shared by gateway and workers for sliding-window rate limiting and worker heartbeat discovery.
- **Workers (Render / Docker):** Docker web service (Singapore region, health check `/healthz`) built from `Dockerfile` (`INSTALL_WORKER_DEPS=true` when using `onnx-text`).

Required environment variables (names only):
- **Gateway (Vercel):** `REDIS_URL`, `API_KEYS`, `WORKER_AUTH_TOKEN`
- **Worker (Render):** `SERVICE`, `REDIS_URL`, `ADVERTISE_URL`, `WORKER_ID`, `WORKER_AUTH_TOKEN`, `MODEL_BACKEND` (plus `MODEL_PATH`, `ORT_INTRA_OP_THREADS`, `MAX_BATCH_SIZE`, `MAX_WAIT_MS` as needed)

**Worker authentication (`WORKER_AUTH_TOKEN`):** When set, the gateway sends `X-Worker-Token` on every worker `/infer` call and the worker enforces it (constant-time `hmac.compare_digest`) on `POST /infer` and `GET /metrics` while keeping `GET /healthz` open. If unset (e.g. local dev, `docker-compose.yml`, or `k8s/` with Prometheus scraping), the worker logs a startup warning and allows unauthenticated access.

**Live deployment notes:**
- The live demo runs the `hash-embed` backend unless stated otherwise.
- The benchmark tables in `## Findings` were measured on a local long-running setup (Apple M4, loopback), not the live deployment.
- On serverless (Vercel), the gateway's in-process state (registry cache, in-flight counts, circuit breaker) is per-instance, so power-of-two-choices routing is effectively random there.
- On Render's free tier, the worker sleeps after ~15 minutes without inbound traffic, so its Redis heartbeat expires and the gateway reports no live workers (`503 {"detail":"no live workers"}`) until a request wakes it; keep it awake with an external `/healthz` pinger (e.g., cron-job.org or UptimeRobot every 5 minutes) or use a paid always-on instance.

## HalluciSense integration

### HalluciSense contract: UNVERIFIED

The HTTP adapter in `inferflow/gateway/scorer.py` assumes:
- **Request JSON:** `{"prompt": "<str>", "response": "<str>"}` (`_build_payload`)
- **Response JSON:** `{"h_score": <float>}` (also checks `"hScore"` and `"score"`; `_extract_score`)

Edit `_build_payload` and `_extract_score` in [inferflow/gateway/scorer.py](inferflow/gateway/scorer.py) once verified against a live HalluciSense deployment. `scripts/mock_hallucisense.py` is a fixed-score stand-in for local demos.

## Findings

Measured with `onnx-text` (`models/minilm`, `sentence-transformers/all-MiniLM-L6-v2`) on **Apple M4 (10 cores)**, `macOS-27.2.1-arm64-arm-64bit`, Python `3.10.12`, with 2 gateway uvicorn workers (`5,000` requests after `500` warm-up requests).

- **Per-item CPU time is flat across batch sizes, so batching gives no throughput gain at high concurrency on CPU; the system at batch size 1 runs near the model's ceiling.** At concurrency 64 (`W=1, ORT_INTRA_OP_THREADS=6`), `MAX_BATCH_SIZE=1` reaches `194.0 [191.6–210.3] req/s` (`idle=0.006`), whereas `MAX_BATCH_SIZE=16` is slower at equal worker count across all `W` in `{1, 2, 3}` with non-overlapping throughput ranges (`173.1–205.4` vs `115.7–137.1 req/s` at `W=1`, `150.0–212.7` vs `120.6–170.3 req/s` at `W=2` — wait: `189.5–289.7` vs `117.7–173.5 req/s` at `W=3`, and `191.6–210.3` vs `111.6–153.2 req/s` in the wait sweep). At concurrency 16 (lower HTTP/gateway contention), `MAX_BATCH_SIZE=16` reaches `229.1–229.8 req/s` (`mean_batch=7.85–7.97`, `idle=0.002–0.003`) vs `191.7 req/s` at `MAX_BATCH_SIZE=1`.
- **Reducing `MAX_WAIT_MS` does not close the `c=64` gap:** In the `MAX_WAIT_MS` sweep (`0, 1, 2, 5, 10`), `MAX_BATCH_SIZE=16` at `c=64` stays at `116.8–128.3 req/s` (`idle=0.458–0.521`) even at `MAX_WAIT_MS=0` (`128.3 req/s`), so the default `MAX_WAIT_MS=10` is kept unchanged.
- **Worker scaling is not demonstrated on a single shared machine:** Throughput ranges for `W=1` (`173.1–205.4 req/s`), `W=2` (`150.0–212.7 req/s`), and `W=3` (`189.5–289.7 req/s`) overlap; gaps under ~30% are within run-to-run noise on this shared host.
- **Batcher queue-drain fix:** Fixing `DynamicBatcher._collect()` to drain already-queued items (`get_nowait()`) before checking `max_wait_ms` raised `mean_batch_size` through the gateway from `1.16` to `3.53` in diagnostic runs.
- **ONNX parity:** Across 50 varied sentences (short, >128 tokens, punctuation, numbers, non-English, empty/whitespace), `OnnxTextModel` matches `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` with `1.000000` min/mean cosine similarity at matched `max_seq_length=128`, and `0.960052` min (`0.998712` mean) against default `max_seq_length=256`.
- **Chaos failover:** Killing 1 of 3 `onnx-text` workers with `SIGKILL` during steady keyless load at concurrency 16 resulted in `0` failed requests out of `6,814` (`0.00s` recovery, `p99=150.4 ms` in the 5s after kill).

### Thread-Pinned Matrix (`64` `routing_key`s, Interleaved 5-Repetition Runs)

| `MAX_BATCH_SIZE` | Workers | `ORT_INTRA_OP_THREADS` | Throughput (req/s) `[min–max]` | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6 | 185.9 [173.1–205.4] | 341.7 | 358.6 | 373.8 | 1.00 |
| 1 | 2 | 3 | 197.8 [150.0–212.7] | 279.8 | 931.7 | 1704.0 | 1.00 |
| 1 | 3 | 2 | 221.5 [189.5–289.7] | 35.9 | 622.6 | 651.0 | 1.00 |
| 16 | 1 | 6 | 122.9 [115.7–137.1] | 327.9 | 1594.3 | 2501.7 | 2.52 |
| 16 | 2 | 3 | 137.9 [120.6–170.3] | 298.7 | 1456.9 | 2266.2 | 1.76 |
| 16 | 3 | 2 | 132.3 [117.7–173.5] | 313.3 | 1498.4 | 2328.1 | 1.51 |

Source: [results/benchmarks.md](results/benchmarks.md) ([results/benchmarks.json](results/benchmarks.json)).

### `MAX_WAIT_MS` Sweep (`W=1`, `ORT_INTRA_OP_THREADS=6`, `64` `routing_key`s, Concurrency 64 / 16 / 256)

| Concurrency | `MAX_BATCH_SIZE` | `MAX_WAIT_MS` | Throughput (req/s) `[min–max]` | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch | Idle Frac | Deadline:Full |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 10 | 194.0 [191.6–210.3] | 329.6 | 340.7 | 349.3 | 1.00 | 0.006 | 0:5000 |
| 64 | 16 | 0 | 128.3 [111.6–134.9] | 322.9 | 1478.3 | 2387.4 | 1.28 | 0.458 | 3883:23 |
| 64 | 16 | 1 | 122.3 [120.2–153.2] | 342.5 | 1523.4 | 2375.1 | 1.34 | 0.469 | 3716:14 |
| 64 | 16 | 2 | 126.7 [107.0–137.8] | 342.2 | 1504.8 | 2394.3 | 1.48 | 0.471 | 3367:12 |
| 64 | 16 | 5 | 126.0 [110.4–145.7] | 322.7 | 1521.8 | 2360.2 | 1.91 | 0.488 | 2607:15 |
| 64 | 16 | 10 | 116.8 [113.2–143.9] | 347.4 | 1676.1 | 2701.8 | 2.49 | 0.521 | 1975:24 |
| 16 | 1 | 10 | 191.7 [191.1–192.2] | 83.4 | 85.6 | 87.0 | 1.00 | 0.003 | 0:5000 |
| 16 | 16 | 0 | 229.8 [229.3–230.1] | 69.3 | 75.4 | 80.2 | 7.91 | 0.002 | 632:0 |
| 16 | 16 | 10 | 229.5 [228.9–229.9] | 69.4 | 75.5 | 80.9 | 7.97 | 0.003 | 627:0 |
| 256 | 1 | 10 | 135.6 [127.3–138.8] | 1250.4 | 5516.6 | 7985.2 | 1.00 | 0.324 | 0:5000 |
| 256 | 16 | 0 | 125.3 [114.0–136.6] | 1381.0 | 5867.8 | 8618.1 | 1.33 | 0.424 | 3733:17 |
| 256 | 16 | 10 | 113.4 [105.8–134.5] | 1525.4 | 6461.9 | 9906.6 | 2.53 | 0.522 | 1970:5 |

Source: [results/wait_sweep.md](results/wait_sweep.md) ([results/wait_sweep.json](results/wait_sweep.json)).

### ONNX Parity Check

| Metric | Value |
|---|---:|
| Min cosine similarity (`max_seq_length=128`) | 1.000000 |
| Mean cosine similarity (`max_seq_length=128`) | 1.000000 |
| Min cosine similarity (default `max_seq_length=256`) | 0.960052 |
| Mean cosine similarity (default `max_seq_length=256`) | 0.998712 |

Source: [results/parity.md](results/parity.md).

### Chaos Test (Keyless `SIGKILL` Failover)

| Metric | Value |
|---|---:|
| Total requests | 6,814 |
| Successful (`200`) | 6,814 |
| Failed requests | 0 |
| Failed by status | none |
| Time until error rate returned to zero | 0.00s |
| p99 latency in 5s after kill | 150.4 ms |

Source: [results/chaos.md](results/chaos.md).

## Limitations

- **Single-machine benchmarks:** The load generator, gateway, Redis, and all workers share one 10-core host over loopback, so CPU contention affects multi-worker and high-concurrency runs.
- **Run-to-run noise:** Identical configs varied substantially across runs (e.g. `150.0–212.7 req/s` for `W=2, threads=3, MAX_BATCH_SIZE=1`, `189.5–289.7 req/s` for `W=3, threads=2, MAX_BATCH_SIZE=1`, and `120.6–170.3 req/s` for `W=2, threads=3, MAX_BATCH_SIZE=16`), so differences under ~30% are within noise.
- **Redis single point of failure:** Rate limiting and worker discovery depend on a single Redis instance; rate-limit state is lost on Redis restart.
- **HalluciSense adapter contract is unverified:** Payload and response field names in `inferflow/gateway/scorer.py` are assumed (see below).
- **Kubernetes manifests:** Validated against schema in CI, but not tested on a live cluster.

## How to reproduce

```bash
python scripts/export_model.py
PYTHONPATH=. python scripts/parity_check.py
python scripts/benchmark.py                  # full matrix (keyless, 64_keys, pinned_64_keys)
python scripts/benchmark.py --pinned-only    # interleaved 5-rep pinned matrix only
python scripts/benchmark.py --wait-sweep     # MAX_WAIT_MS sweep at concurrency 64, 16, 256
python scripts/chaos_test.py                 # 3-worker SIGKILL failover test
pytest -v
```

Reproduce both suites or run ad-hoc load tests:

```bash
python scripts/benchmark.py
python scripts/chaos_test.py
python scripts/loadtest.py --url http://localhost:8000/v1/infer --key dev-key -c 64 -n 5000
python scripts/loadtest.py --url http://localhost:8000/v1/infer --key dev-key -c 64 -n 5000 --reliability
```

## Design notes and limits

- Redis is a single point of failure for rate limiting and discovery; use Sentinel or Cluster in production. Rate-limit state is lost if Redis restarts.
- Failover can retry a request whose first attempt failed after reaching the worker, so inference is assumed idempotent.
- The default models are lightweight stand-ins; the value of the project is the serving layer around them.
- Kubernetes manifests are validated in CI but need a real cluster (and metrics-server for the HPA) to exercise.
