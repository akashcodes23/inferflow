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
| **Routing** | Consistent-hash ring with virtual nodes; the same `routing_key` sticks to the same worker, and a node change remaps only ~1/N keys. One automatic failover to the next node. |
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

Worker: `REDIS_URL`, `WORKER_ID`, `ADVERTISE_URL`, `MODEL_BACKEND`, `MODEL_PATH`, `MAX_BATCH_SIZE`, `MAX_WAIT_MS`, `MAX_QUEUE_SIZE`, `HEARTBEAT_INTERVAL_S`, `HEARTBEAT_TTL_S`.

## HalluciSense integration

`inferflow/gateway/scorer.py` sends `{"prompt", "response"}` to `HALLUCISENSE_URL + HALLUCISENSE_PATH` and reads `h_score` from the reply. Adjust `_build_payload` and `_extract_score` to match your deployment's actual contract. `scripts/mock_hallucisense.py` is a fixed-score stand-in for local demos.

## Benchmarks

Measured with `onnx-text` (`models/minilm`, `all-MiniLM-L6-v2`) on **Apple M4 (10 cores)**, `macOS-27.2.1-arm64-arm-64bit`, Python `3.10.12`. Each cell runs 5,000 requests at concurrency 64 after a 500-request warm-up (median of 3 repetitions; raw runs in [results/benchmarks.json](results/benchmarks.json) and [results/benchmarks.md](results/benchmarks.md)).

| `MAX_BATCH_SIZE` | Workers | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 178.1 | 276.7 | 931.9 | 1461.1 | 1.00 |
| 1 | 2 | 175.2 | 275.4 | 943.2 | 1416.9 | 1.00 |
| 1 | 4 | 181.4 | 330.6 | 783.5 | 1274.2 | 1.00 |
| 16 | 1 | 174.1 | 332.7 | 985.9 | 1544.0 | 1.33 |
| 16 | 2 | 174.4 | 272.1 | 983.8 | 1504.5 | 1.42 |
| 16 | 4 | 175.0 | 275.1 | 947.0 | 1388.4 | 1.45 |

**Single-machine caveat:** The load generator, gateway, Redis, and all worker processes share the same 10-core machine over loopback. Adding more workers does not improve throughput here (~174–181 req/s across 1, 2, and 4 workers) for two reasons: (1) ONNX Runtime's `CPUExecutionProvider` uses a multi-threaded thread pool by default, so one worker already saturates the CPU cores and extra workers on the same host only add thread contention; and (2) `benchmark.py` uses a single API key without varied `routing_key`s, so consistent hashing routes all traffic to one primary worker while ~5–6 ms inference times flush batches at ~1.3–1.5 items before `MAX_BATCH_SIZE=16` fills. Horizontal scaling requires separate hosts/CPU quotas per worker.

### Chaos test (worker `SIGKILL` failover)

Steady load at concurrency 16 with varied `routing_key`s (`user-0`..`user-63`) against 3 `onnx-text` workers; `chaos-worker-0` was killed with `SIGKILL` at `t = 10s` and load continued for 20s ([results/chaos.md](results/chaos.md)):

| Metric | Value |
|---|---:|
| Total requests | 5,975 |
| Successful (`200`) | 5,975 |
| Failed requests | 0 |
| Failed by status | none |
| Time until error rate returned to zero | 0.00s |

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
