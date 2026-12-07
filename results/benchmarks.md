# InferFlow Benchmarks (`onnx-text` / `all-MiniLM-L6-v2`)

## Environment

- **CPU:** Apple M4 (10 cores)
- **OS:** macOS-27.2.1-arm64-arm-64bit
- **Python:** 3.10.12
- **Model:** `onnx-text` (`models/minilm`)
- **Workload:** 5,000 requests @ concurrency 64 (after 500 warm-up requests), median of 3 runs

## Results (Median of 3 Runs)

| `MAX_BATCH_SIZE` | Workers | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Mean Batch Size |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 178.1 | 276.7 | 931.9 | 1461.1 | 1.00 |
| 1 | 2 | 175.2 | 275.4 | 943.2 | 1416.9 | 1.00 |
| 1 | 4 | 181.4 | 330.6 | 783.5 | 1274.2 | 1.00 |
| 16 | 1 | 174.1 | 332.7 | 985.9 | 1544.0 | 1.33 |
| 16 | 2 | 174.4 | 272.1 | 983.8 | 1504.5 | 1.42 |
| 16 | 4 | 175.0 | 275.1 | 947.0 | 1388.4 | 1.45 |
