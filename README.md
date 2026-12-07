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

## Benchmarks

Measured with `onnx-text` (`models/minilm`, `all-MiniLM-L6-v2`) on **Apple M4 (10 cores)**, `macOS-27.2.1-arm64-arm-64bit`, Python `3.10.12`, with 2 gateway uvicorn workers. Each cell runs 5,000 requests at concurrency 64 after a 500-request warm-up (median of 3 repetitions; raw runs in [results/benchmarks.json](results/benchmarks.json) and [results/benchmarks.md](results/benchmarks.md)).

### Keyless Routing (Power-of-Two-Choices, Median of 3 Runs)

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

### 64 Distinct `routing_key`s (Thread-Pinned: `ORT_INTRA_OP_THREADS = floor(6 / W)`, Median of 3 Runs)

| `MAX_BATCH_SIZE` | Workers | `ORT_INTRA_OP_THREADS` | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6 | 205.7 | 309.3 | 319.3 | 406.0 | 1.00 |
| 1 | 2 | 3 | 202.0 | 496.2 | 591.9 | 606.4 | 1.00 |
| 1 | 4 | 1 | 121.8 | 349.7 | 1545.4 | 2342.6 | 1.00 |
| 16 | 1 | 6 | 111.9 | 371.8 | 1733.8 | 2825.6 | 2.32 |
| 16 | 2 | 3 | 111.5 | 377.1 | 1746.7 | 2616.0 | 1.64 |
| 16 | 4 | 1 | 102.2 | 410.1 | 1916.7 | 3054.3 | 1.39 |

**What these runs show:**
- **Thread pinning fixes the 2-worker oversubscription collapse:** Without pinning, `W=2` drops from `165.8` to `121.6 req/s` (`p95=1508.9 ms`, `p99=2430.5 ms`). Pinning `ORT_INTRA_OP_THREADS = floor(6 / W)` keeps `W=2` (`3` threads/worker) at `202.0 req/s` (vs `205.7 req/s` at `W=1`, `6` threads) and cuts tail latency from `1508.9 / 2430.5 ms` down to `591.9 / 606.4 ms`. At `W=4` (`1` thread/worker), the 4 workers receive 4 total threads instead of 6 and share the 10-core host with 2 gateway workers, Redis, and the load generator, so throughput drops to `121.8 req/s`.
- **Batching does not help on CPU here:** Enabling `MAX_BATCH_SIZE=16` drops throughput (`205.7` -> `111.9 req/s` at `W=1, threads=6`) and increases `p99` (`406.0` -> `2825.6 ms`). Direct `OnnxTextModel` measurements on the 24-word inputs show padding waste is modest (`0.0%` at `bs=1` to `8.7%` at `bs=16`: `31.50` real vs `34.52` padded tokens/item), while per-item CPU inference time stays nearly flat (`3.73 ms/item` at `bs=1`, `3.67 ms/item` at `bs=4`, `3.81 ms/item` at `bs=16`; `262–295 items/s`). Batching adds queue wait and larger execution bursts (`60.91 ms/batch` at `bs=16`) without reducing compute per item.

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
