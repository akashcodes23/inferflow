# InferFlow Chaos Test Results

## Scenario

- **Setup:** 3 workers (`onnx-text`, `models/minilm`, `MAX_BATCH_SIZE=16`), 1 gateway, Redis
- **Load:** steady load at concurrency 16 with varied `routing_key` (`user-0`..`user-63`)
- **Fault:** `SIGKILL` sent to `chaos-worker-0` at `t = 10s`; load continued for `20s`

## Summary

| Metric | Value |
|---|---:|
| Total requests | 5,975 |
| Successful (`200`) | 5,975 |
| Failed requests | 0 |
| Failed by status | none |
| Time until error rate returned to zero | 0.00s |

## Per-Second Timeline (Relative to `SIGKILL` at `t = 0s`)

| Second (`t - t_kill`) | Requests | Errors |
|---:|---:|---:|
| -10s | 221 | 0 |
| -9s | 225 | 0 |
| -8s | 202 | 0 |
| -7s | 188 | 0 |
| -6s | 182 | 0 |
| -5s | 177 | 0 |
| -4s | 189 | 0 |
| -3s | 185 | 0 |
| -2s | 198 | 0 |
| -1s | 197 | 0 |
| +0s | 202 | 0 |
| +1s | 187 | 0 |
| +2s | 185 | 0 |
| +3s | 195 | 0 |
| +4s | 206 | 0 |
| +5s | 205 | 0 |
| +6s | 214 | 0 |
| +7s | 216 | 0 |
| +8s | 222 | 0 |
| +9s | 205 | 0 |
| +10s | 198 | 0 |
| +11s | 188 | 0 |
| +12s | 191 | 0 |
| +13s | 187 | 0 |
| +14s | 194 | 0 |
| +15s | 212 | 0 |
| +16s | 195 | 0 |
| +17s | 196 | 0 |
| +18s | 194 | 0 |
| +19s | 200 | 0 |
| +20s | 19 | 0 |
