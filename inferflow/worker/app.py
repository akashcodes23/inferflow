"""Inference worker: HTTP front for the dynamic batcher + registry heartbeat."""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging

import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from ..config import WorkerConfig
from ..registry import WorkerRegistry
from .batcher import DynamicBatcher, QueueFull
from .models import load_model

log = logging.getLogger("inferflow.worker")


class InferRequest(BaseModel):
    input: str = Field(min_length=1, max_length=20_000)


def create_app(config: WorkerConfig | None = None, redis_client: aioredis.Redis | None = None, model=None) -> FastAPI:
    cfg = config or WorkerConfig()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        if not cfg.worker_auth_token:
            log.warning("WORKER_AUTH_TOKEN is unset; /infer and /metrics are unauthenticated")

        mdl = model or load_model(cfg.model_backend, cfg.model_path)
        batcher = DynamicBatcher(mdl, cfg.max_batch_size, cfg.max_wait_ms, cfg.max_queue_size)
        await batcher.start()
        app.state.batcher = batcher
        app.state.model_name = mdl.name

        redis = redis_client or aioredis.from_url(
            cfg.redis_url,
            decode_responses=True,
            socket_connect_timeout=5.0,
            socket_timeout=5.0,
        )
        registry = WorkerRegistry(redis)
        stop = asyncio.Event()

        async def heartbeat() -> None:
            while not stop.is_set():
                try:
                    await registry.register(cfg.worker_id, cfg.advertise_url, cfg.heartbeat_ttl_s)
                except Exception:  # Redis blip: keep trying, gateway just won't see us meanwhile
                    log.warning("heartbeat failed", exc_info=True)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=cfg.heartbeat_interval_s)

        # register before serving so the gateway can route to us immediately
        with contextlib.suppress(Exception):
            await registry.register(cfg.worker_id, cfg.advertise_url, cfg.heartbeat_ttl_s)
        hb = asyncio.create_task(heartbeat(), name="heartbeat")
        try:
            yield
        finally:
            stop.set()
            await hb
            with contextlib.suppress(Exception):
                await registry.deregister(cfg.worker_id)
            await batcher.stop()
            if redis_client is None:
                await redis.aclose()

    app = FastAPI(title="InferFlow Worker", lifespan=lifespan)

    async def require_worker_token(x_worker_token: str | None = Header(default=None)) -> None:
        if not cfg.worker_auth_token:
            return
        if x_worker_token and hmac.compare_digest(x_worker_token, cfg.worker_auth_token):
            return
        raise HTTPException(status_code=401, detail="invalid or missing worker token")

    @app.post("/infer")
    async def infer(req: InferRequest, _: None = Depends(require_worker_token)) -> dict:
        try:
            result = await app.state.batcher.submit(req.input)
        except QueueFull:
            raise HTTPException(status_code=503, detail="worker queue full", headers={"Retry-After": "1"})
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"inference failed: {type(exc).__name__}")
        return {"worker_id": cfg.worker_id, "model": app.state.model_name, "result": result}

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok", "worker_id": cfg.worker_id}

    @app.get("/metrics")
    async def metrics_endpoint(_: None = Depends(require_worker_token)) -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def app_factory() -> FastAPI:  # uvicorn --factory inferflow.worker.app:app_factory
    return create_app()
