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

| `MAX_BATCH_SIZE` | Workers | `ORT_INTRA_OP_THREADS` | Throughput (req/s) [min–max] | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6 | 185.9 [173.1–205.4] | 341.7 | 358.6 | 373.8 | 1.00 |
| 1 | 2 | 3 | 197.8 [150.0–212.7] | 279.8 | 931.7 | 1704.0 | 1.00 |
| 1 | 3 | 2 | 221.5 [189.5–289.7] | 35.9 | 622.6 | 651.0 | 1.00 |
| 16 | 1 | 6 | 122.9 [115.7–137.1] | 327.9 | 1594.3 | 2501.7 | 2.52 |
| 16 | 2 | 3 | 137.9 [120.6–170.3] | 298.7 | 1456.9 | 2266.2 | 1.76 |
| 16 | 3 | 2 | 132.3 [117.7–173.5] | 313.3 | 1498.4 | 2328.1 | 1.51 |
