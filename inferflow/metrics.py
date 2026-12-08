"""Prometheus metrics for both services (each process only exposes what it uses)."""
from prometheus_client import Counter, Gauge, Histogram

_LAT = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)

# ---- gateway ----
GATEWAY_REQUESTS = Counter("inferflow_gateway_requests_total", "Gateway requests", ["route", "status"])
GATEWAY_LATENCY = Histogram("inferflow_gateway_request_seconds", "End-to-end gateway latency", ["route"], buckets=_LAT)
GATEWAY_RATE_LIMITED = Counter("inferflow_gateway_rate_limited_total", "Requests rejected by the rate limiter", ["client"])
GATEWAY_UPSTREAM_ERRORS = Counter("inferflow_gateway_upstream_errors_total", "Failed calls to workers", ["reason"])
GATEWAY_WORKERS = Gauge("inferflow_gateway_live_workers", "Live workers seen in the registry")
SCORER_REQUESTS = Counter("inferflow_scorer_requests_total", "Reliability scoring calls", ["status"])
SCORER_LATENCY = Histogram("inferflow_scorer_seconds", "Reliability scoring latency", buckets=_LAT)
SCORER_H_SCORE = Histogram("inferflow_scorer_h_score", "Returned H-Score values", buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))

# ---- worker ----
WORKER_BATCH_SIZE = Histogram("inferflow_worker_batch_size", "Items per executed batch", buckets=(1, 2, 4, 8, 16, 32, 64, 128))
WORKER_QUEUE_DEPTH = Gauge("inferflow_worker_queue_depth", "Items waiting to be batched")
WORKER_QUEUE_WAIT = Histogram("inferflow_worker_queue_wait_seconds", "Time an item waits before its batch runs", buckets=_LAT)
WORKER_INFERENCE_LATENCY = Histogram("inferflow_worker_inference_seconds", "Model time per batch", buckets=_LAT)
WORKER_MODEL_BUSY_SECONDS = Counter("inferflow_worker_model_busy_seconds_total", "Cumulative model inference seconds")
WORKER_BATCH_FLUSHES = Counter("inferflow_worker_batch_flushes_total", "Batches flushed by reason", ["reason"])
WORKER_INFERENCE_ERRORS = Counter("inferflow_worker_inference_errors_total", "Batches that raised")
