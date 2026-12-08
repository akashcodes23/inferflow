# InferFlow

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

# 2. export the MiniLM ONNX model and start the stack (redis + 2 onnx-text workers + gateway + prometheus)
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

Gateway: `REDIS_URL`, `API_KEYS` (`key:name,...`), `RATE_LIMIT`, `RATE_WINDOW_S`, `UPSTREAM_TIMEOUT_S`, `VIRTUAL_NODES`, `REGISTRY_REFRESH_S`, `HALLUCISENSE_URL`, `HALLUCISENSE_PATH`, `HALLUCISENSE_API_KEY`, `SCORER_TIMEOUT_S`, `SCORER_BREAKER_THRESHOLD`, `SCORER_BREAKER_COOLDOWN_S`.

Worker: `REDIS_URL`, `WORKER_ID`, `ADVERTISE_URL`, `MODEL_BACKEND`, `MODEL_PATH`, `ORT_INTRA_OP_THREADS`, `MAX_BATCH_SIZE`, `MAX_WAIT_MS`, `MAX_QUEUE_SIZE`, `HEARTBEAT_INTERVAL_S`, `HEARTBEAT_TTL_S`.

## HalluciSense integration

`inferflow/gateway/scorer.py` sends `{"prompt", "response"}` to `HALLUCISENSE_URL + HALLUCISENSE_PATH` and reads `h_score` from the reply. Adjust `_build_payload` and `_extract_score` to match your deployment's actual contract. `scripts/mock_hallucisense.py` is a fixed-score stand-in for local demos.

## Findings

Measured with `onnx-text` (`models/minilm`, `all-MiniLM-L6-v2`) on **Apple M4 (10 cores)**, `macOS-27.2.1-arm64-arm-64bit`, Python `3.10.12`, with 2 gateway uvicorn workers (`5,000` requests @ concurrency `64` after `500` warm-up requests; raw runs in [results/benchmarks.json](results/benchmarks.json) and [results/benchmarks.md](results/benchmarks.md)). **Note:** the load generator, gateway, Redis, and all workers share the same 10-core machine.

- **Per-item CPU time is flat across batch sizes (~3.7 ms), so batching gives no throughput gain for this model on CPU; the system at batch size 1 runs near the model's ceiling.** Direct `OnnxTextModel` measurements (`ORT_INTRA_OP_THREADS=6`) on the 24-word inputs measured `3.73 ms/item` at `bs=1` (`268.1 items/s`), `3.67 ms/item` at `bs=4` (`272.7 items/s`), and `3.81 ms/item` at `bs=16` (`262.7 items/s`), with `0.0%` to `8.7%` padding waste. End-to-end at `MAX_BATCH_SIZE=1` (`W=3, threads=2`) reaches `221.5 req/s` median (`289.7 req/s` max), near the direct model ceiling.
- **Gaps under ~30% are within run-to-run noise** on this shared host, since identical configs varied `112–154 req/s` across runs (e.g. `W=1, threads=6, MAX_BATCH_SIZE=16` varied `111.9–153.8 req/s`, and `W=2, threads=3, MAX_BATCH_SIZE=1` varied `150.0–212.7 req/s`).
- **Thread pinning (`ORT_INTRA_OP_THREADS = floor(6 / W)`) prevents multi-worker oversubscription:** Without pinning, `W=2` and `W=4` dropped from `165.8` to `121.6` and `106.7 req/s` (`p99` `2.4–2.8s`). With `W * threads = 6`, `MAX_BATCH_SIZE=1` holds `185.9` (`W=1`), `197.8` (`W=2`), and `221.5 req/s` (`W=3`).
- **ORT memory-pattern / shape-bucketing variants did not change throughput:** Under `W=1, threads=6, MAX_BATCH_SIZE=16`, `baseline` (`145.1 req/s`), `enable_mem_pattern=False` (`153.8 req/s`), `enable_mem_pattern=False` + `enable_cpu_mem_arena=False` (`144.5 req/s`), and power-of-2 batch × multiple-of-16 seq bucketing (`147.7 req/s`, `mean_batch=6.14`) all stayed within the same noise band.
- **ONNX parity (`scripts/parity_check.py`):** `Min cosine similarity: 1.000000`, `Mean cosine similarity: 1.000000` across 50 varied sentences vs. `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")`.

### 64 Distinct `routing_key`s (Thread-Pinned, Interleaved 5-Repetition Matrix: Median `[min–max]`)

| `MAX_BATCH_SIZE` | Workers | `ORT_INTRA_OP_THREADS` | Throughput (req/s) `[min–max]` | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6 | 185.9 [173.1–205.4] | 341.7 | 358.6 | 373.8 | 1.00 |
| 1 | 2 | 3 | 197.8 [150.0–212.7] | 279.8 | 931.7 | 1704.0 | 1.00 |
| 1 | 3 | 2 | 221.5 [189.5–289.7] | 35.9 | 622.6 | 651.0 | 1.00 |
| 16 | 1 | 6 | 122.9 [115.7–137.1] | 327.9 | 1594.3 | 2501.7 | 2.52 |
| 16 | 2 | 3 | 137.9 [120.6–170.3] | 298.7 | 1456.9 | 2266.2 | 1.76 |
| 16 | 3 | 2 | 132.3 [117.7–173.5] | 313.3 | 1498.4 | 2328.1 | 1.51 |

### Keyless Routing (Power-of-Two-Choices, Unpinned, Median of 3 Runs)

| `MAX_BATCH_SIZE` | Workers | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 193.0 | 330.8 | 344.5 | 350.6 | 1.00 |
| 1 | 2 | 107.8 | 407.4 | 1707.0 | 2699.3 | 1.00 |
| 1 | 4 | 98.5 | 451.2 | 1856.8 | 3021.3 | 1.00 |
| 16 | 1 | 113.6 | 328.4 | 1747.8 | 2742.7 | 3.06 |
| 16 | 2 | 126.5 | 342.8 | 1504.8 | 2379.7 | 1.70 |
| 16 | 4 | 107.2 | 412.3 | 1769.6 | 2774.3 | 1.25 |

### 64 Distinct `routing_key`s (Consistent Hashing, Unpinned Threads, Median of 3 Runs)

| `MAX_BATCH_SIZE` | Workers | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 165.8 | 384.6 | 397.3 | 402.6 | 1.00 |
| 1 | 2 | 121.6 | 369.1 | 1508.9 | 2430.5 | 1.00 |
| 1 | 4 | 106.7 | 413.6 | 1713.0 | 2770.0 | 1.00 |
| 16 | 1 | 122.0 | 320.0 | 1620.1 | 2604.8 | 3.15 |
| 16 | 2 | 112.4 | 382.8 | 1690.6 | 2791.8 | 1.71 |
| 16 | 4 | 105.7 | 420.0 | 1761.2 | 2788.0 | 1.38 |

### Chaos test (keyless `SIGKILL` failover)

Steady keyless load at concurrency 16 (power-of-two-choices routing) against 3 `onnx-text` workers; `chaos-worker-0` was killed with `SIGKILL` at `t = 10s` and load continued for 20s ([results/chaos.md](results/chaos.md)):

| Metric | Value |
|---|---:|
| Total requests | 6,814 |
| Successful (`200`) | 6,814 |
| Failed requests | 0 |
| Failed by status | none |
| Time until error rate returned to zero | 0.00s |
| p99 latency in 5s after kill | 150.4 ms |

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
