# InferFlow Chaos Test Results

## Scenario

- **Setup:** 3 workers (`onnx-text`, `models/minilm`, `MAX_BATCH_SIZE=16`), 1 gateway, Redis
- **Load:** steady keyless load at concurrency 16 (power-of-two-choices routing)
- **Fault:** `SIGKILL` sent to `chaos-worker-0` at `t = 10s`; load continued for `20s`

## Summary

| Metric | Value |
|---|---:|
| Total requests | 6,814 |
| Successful (`200`) | 6,814 |
| Failed requests | 0 |
| Failed by status | none |
| Time until error rate returned to zero | 0.00s |
| p99 latency in 5s after kill | 150.4 ms |

## Per-Second Timeline (Relative to `SIGKILL` at `t = 0s`)

| Second (`t - t_kill`) | Requests | Errors |
|---:|---:|---:|
| -10s | 241 | 0 |
| -9s | 247 | 0 |
| -8s | 239 | 0 |
| -7s | 221 | 0 |
| -6s | 230 | 0 |
| -5s | 237 | 0 |
| -4s | 234 | 0 |
| -3s | 234 | 0 |
| -2s | 226 | 0 |
| -1s | 228 | 0 |
| +0s | 221 | 0 |
| +1s | 217 | 0 |
| +2s | 213 | 0 |
| +3s | 197 | 0 |
| +4s | 231 | 0 |
| +5s | 224 | 0 |
| +6s | 217 | 0 |
| +7s | 212 | 0 |
| +8s | 216 | 0 |
| +9s | 233 | 0 |
| +10s | 237 | 0 |
| +11s | 230 | 0 |
| +12s | 229 | 0 |
| +13s | 217 | 0 |
| +14s | 233 | 0 |
| +15s | 220 | 0 |
| +16s | 227 | 0 |
| +17s | 226 | 0 |
| +18s | 232 | 0 |
| +19s | 225 | 0 |
| +20s | 20 | 0 |
