"""API gateway: auth -> rate limit -> consistent-hash routing -> worker -> (optional) reliability score."""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import time

import httpx
import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from redis.exceptions import RedisError

from .. import metrics
from ..config import GatewayConfig
from ..registry import WorkerRegistry
from .ratelimit import RateLimiter
from .router import HashRing
from .scorer import HalluciSenseScorer


class InferRequest(BaseModel):
    input: str = Field(min_length=1, max_length=20_000)
    routing_key: str | None = Field(default=None, max_length=200, description="Sticky-routing key; defaults to the caller")
    reliability: bool = Field(default=False, description="Score the response with HalluciSense (needs a text output)")


def create_app(config: GatewayConfig | None = None, redis_client: aioredis.Redis | None = None,
               http_client: httpx.AsyncClient | None = None, scorer: HalluciSenseScorer | None = None) -> FastAPI:
    cfg = config or GatewayConfig()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        redis = redis_client or aioredis.from_url(
            cfg.redis_url,
            decode_responses=True,
            socket_connect_timeout=5.0,
            socket_timeout=5.0,
        )
        app.state.redis = redis
        app.state.registry = WorkerRegistry(redis)
        app.state.limiter = RateLimiter(redis, cfg.rate_limit, cfg.rate_window_s)
        app.state.ring = HashRing(virtual_nodes=cfg.virtual_nodes)
        app.state.in_flight: dict[str, int] = {}
        app.state.http = http_client or httpx.AsyncClient(timeout=cfg.upstream_timeout_s)
        app.state.scorer = scorer or HalluciSenseScorer(
            cfg.hallucisense_url, cfg.hallucisense_path, cfg.hallucisense_api_key,
            cfg.scorer_timeout_s, cfg.scorer_breaker_threshold, cfg.scorer_breaker_cooldown_s)
        try:
            yield
        finally:
            if http_client is None:
                await app.state.http.aclose()
            if scorer is None:
                await app.state.scorer.aclose()
            if redis_client is None:
                await redis.aclose()

    app = FastAPI(title="InferFlow Gateway", lifespan=lifespan)

    async def authenticate(x_api_key: str | None = Header(default=None)) -> str:
        if x_api_key:
            for key, name in cfg.api_keys.items():
                if hmac.compare_digest(key, x_api_key):  # constant-time compare
                    return name
        raise HTTPException(status_code=401, detail="invalid or missing API key")

    refresh_lock = asyncio.Lock()
    last_refresh = {"at": 0.0}

    async def refresh_ring(request: Request, force: bool = False) -> HashRing:
        """Re-read the worker registry at most every registry_refresh_s (not once per request)."""
        state = request.app.state
        if force or time.monotonic() - last_refresh["at"] >= cfg.registry_refresh_s:
            async with refresh_lock:  # one request refreshes; the rest reuse the result
                if force or time.monotonic() - last_refresh["at"] >= cfg.registry_refresh_s:
                    workers = await state.registry.live_workers()
                    metrics.GATEWAY_WORKERS.set(len(workers))
                    state.ring.update(workers)
                    last_refresh["at"] = time.monotonic()
        return state.ring

    @app.post("/v1/infer")
    async def infer(req: InferRequest, request: Request, response: Response, client: str = Depends(authenticate)) -> dict:
        started = time.perf_counter()
        status = 200
        try:
            try:
                limit = await request.app.state.limiter.check(client)
            except RedisError:
                status = 503
                raise HTTPException(status_code=503, detail="redis unavailable")
            response.headers["X-RateLimit-Limit"] = str(cfg.rate_limit)
            response.headers["X-RateLimit-Remaining"] = str(limit.remaining)
            if not limit.allowed:
                metrics.GATEWAY_RATE_LIMITED.labels(client).inc()
                status = 429
                raise HTTPException(status_code=429, detail="rate limit exceeded", headers={"Retry-After": str(limit.retry_after_s)})

            try:
                ring = await refresh_ring(request)
                in_flight: dict[str, int] = request.app.state.in_flight
                candidates = (
                    ring.candidates(req.routing_key, count=2)
                    if req.routing_key
                    else ring.p2c_candidates(in_flight)
                )
                if not candidates:  # cache may be stale-empty: look once more before giving up
                    ring = await refresh_ring(request, force=True)
                    candidates = (
                        ring.candidates(req.routing_key, count=2)
                        if req.routing_key
                        else ring.p2c_candidates(in_flight)
                    )
            except RedisError:
                status = 503
                raise HTTPException(status_code=503, detail="redis unavailable")
            if not candidates:
                status = 503
                raise HTTPException(status_code=503, detail="no live workers")

            upstream = None
            last_reason = "unknown"
            worker_headers = {"X-Worker-Token": cfg.worker_auth_token} if cfg.worker_auth_token else None
            for worker_id, url in candidates:  # primary, then one failover
                in_flight[worker_id] = in_flight.get(worker_id, 0) + 1
                try:
                    r = await request.app.state.http.post(
                        f"{url}/infer",
                        json={"input": req.input},
                        headers=worker_headers,
                    )
                    if r.status_code == 503:
                        last_reason = "overloaded"
                        metrics.GATEWAY_UPSTREAM_ERRORS.labels(last_reason).inc()
                        continue
                    r.raise_for_status()
                    upstream = r.json()
                    break
                except httpx.TimeoutException:
                    last_reason = "timeout"
                except httpx.HTTPError:
                    last_reason = "error"
                finally:
                    in_flight[worker_id] = max(0, in_flight.get(worker_id, 0) - 1)
                metrics.GATEWAY_UPSTREAM_ERRORS.labels(last_reason).inc()
            if upstream is None:
                last_refresh["at"] = 0.0  # membership may have changed; re-read on the next request
                status = 502
                raise HTTPException(status_code=502, detail=f"upstream failed ({last_reason})")

            result = upstream.get("result", {})
            body = {"worker_id": upstream.get("worker_id"), "model": upstream.get("model"), "result": result}
            if req.reliability:
                text = result.get("text") if isinstance(result, dict) else None
                if text is None:
                    body["reliability"] = {"status": "disabled", "h_score": None, "detail": "model output has no text field"}
                else:
                    body["reliability"] = (await request.app.state.scorer.score(req.input, text)).as_dict()
            return body
        except HTTPException as exc:
            status = exc.status_code
            raise
        finally:
            metrics.GATEWAY_REQUESTS.labels("/v1/infer", str(status)).inc()
            metrics.GATEWAY_LATENCY.labels("/v1/infer").observe(time.perf_counter() - started)

    @app.get("/v1/workers")
    async def workers(request: Request, _: str = Depends(authenticate)) -> dict:
        try:
            return {"workers": await request.app.state.registry.live_workers()}
        except RedisError:
            raise HTTPException(status_code=503, detail="redis unavailable")

    @app.get("/")
    async def root() -> dict:
        return {"service": "inferflow-gateway", "health": "/healthz", "ready": "/readyz", "infer": "/v1/infer"}

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> dict:
        try:
            await request.app.state.redis.ping()
        except Exception:
            raise HTTPException(status_code=503, detail="redis unavailable")
        n = len(await request.app.state.registry.live_workers())
        if n == 0:
            raise HTTPException(status_code=503, detail="no live workers")
        return {"status": "ready", "workers": n}

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def app_factory() -> FastAPI:  # uvicorn --factory inferflow.gateway.app:app_factory
    return create_app()


app = create_app()  # module-level ASGI app for platforms like Vercel
