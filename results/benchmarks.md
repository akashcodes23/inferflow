# InferFlow Benchmarks (`onnx-text` / `all-MiniLM-L6-v2`)

## Environment

- **CPU:** Apple M4 (10 cores)
- **OS:** macOS-27.2.1-arm64-arm-64bit
- **Python:** 3.10.12
- **Model:** `onnx-text` (`models/minilm`)
- **Gateway:** 2 uvicorn workers
- **Workload:** 5,000 requests @ concurrency 64 (after 500 warm-up requests), median of 3 runs

## Keyless Routing (Power-of-Two-Choices, Median of 3 Runs)

| `MAX_BATCH_SIZE` | Workers | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 193.0 | 330.8 | 344.5 | 350.6 | 1.00 |
| 1 | 2 | 107.8 | 407.4 | 1707.0 | 2699.3 | 1.00 |
| 1 | 4 | 98.5 | 451.2 | 1856.8 | 3021.3 | 1.00 |
| 16 | 1 | 113.6 | 328.4 | 1747.8 | 2742.7 | 3.06 |
| 16 | 2 | 126.5 | 342.8 | 1504.8 | 2379.7 | 1.70 |
| 16 | 4 | 107.2 | 412.3 | 1769.6 | 2774.3 | 1.25 |

## 64 Distinct `routing_key`s (Consistent Hashing, Unpinned Threads, Median of 3 Runs)

| `MAX_BATCH_SIZE` | Workers | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 165.8 | 384.6 | 397.3 | 402.6 | 1.00 |
| 1 | 2 | 121.6 | 369.1 | 1508.9 | 2430.5 | 1.00 |
| 1 | 4 | 106.7 | 413.6 | 1713.0 | 2770.0 | 1.00 |
| 16 | 1 | 122.0 | 320.0 | 1620.1 | 2604.8 | 3.15 |
| 16 | 2 | 112.4 | 382.8 | 1690.6 | 2791.8 | 1.71 |
| 16 | 4 | 105.7 | 420.0 | 1761.2 | 2788.0 | 1.38 |

## 64 Distinct `routing_key`s (Thread-Pinned: `ORT_INTRA_OP_THREADS = floor(6 / W)`, Median of 3 Runs)

| `MAX_BATCH_SIZE` | Workers | `ORT_INTRA_OP_THREADS` | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6 | 205.7 | 309.3 | 319.3 | 406.0 | 1.00 |
| 1 | 2 | 3 | 202.0 | 496.2 | 591.9 | 606.4 | 1.00 |
| 1 | 4 | 1 | 121.8 | 349.7 | 1545.4 | 2342.6 | 1.00 |
| 16 | 1 | 6 | 111.9 | 371.8 | 1733.8 | 2825.6 | 2.32 |
| 16 | 2 | 3 | 111.5 | 377.1 | 1746.7 | 2616.0 | 1.64 |
| 16 | 4 | 1 | 102.2 | 410.1 | 1916.7 | 3054.3 | 1.39 |
