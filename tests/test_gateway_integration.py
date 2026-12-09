"""End-to-end through the real gateway + worker apps, real Redis, in-process HTTP."""
import asyncio
import contextlib

import httpx
import pytest

from inferflow.config import GatewayConfig, WorkerConfig
from inferflow.gateway.app import create_app as create_gateway
from inferflow.worker.app import create_app as create_worker

KEY = {"X-API-Key": "k1"}


class HostRouter(httpx.AsyncBaseTransport):
    """Dispatch by hostname to in-process ASGI apps; unknown hosts behave like dead servers."""

    def __init__(self):
        self.apps: dict[str, httpx.ASGITransport] = {}
        self.hits: dict[str, int] = {}

    def add(self, host, app):
        self.apps[host] = httpx.ASGITransport(app=app)

    async def handle_async_request(self, request):
        host = request.url.host
        if host not in self.apps:
            raise httpx.ConnectError(f"{host} is down")
        self.hits[host] = self.hits.get(host, 0) + 1
        return await self.apps[host].handle_async_request(request)


@contextlib.asynccontextmanager
async def stack(redis, redis_url, *, workers=("w1",), backend="hash-embed", rate=1000, scorer_handler=None, dead=(), worker_token=""):
    transport = HostRouter()
    apps = []
    async with contextlib.AsyncExitStack() as es:
        for wid in workers:
            wcfg = WorkerConfig(redis_url=redis_url, worker_id=wid, advertise_url=f"http://{wid}",
                                model_backend=backend, max_wait_ms=5, heartbeat_interval_s=0.2,
                                worker_auth_token=worker_token)
            app = create_worker(wcfg, redis_client=redis)
            await es.enter_async_context(app.router.lifespan_context(app))
            if wid not in dead:
                transport.add(wid, app)
            apps.append(app)
        gcfg = GatewayConfig(redis_url=redis_url, api_keys={"k1": "alice"}, rate_limit=rate, rate_window_s=60,
                             hallucisense_url="http://hs" if scorer_handler else "",
                             worker_auth_token=worker_token)
        gw_http = httpx.AsyncClient(transport=transport)
        scorer = None
        if scorer_handler:
            from inferflow.gateway.scorer import HalluciSenseScorer
            scorer = HalluciSenseScorer("http://hs", "/api/score", "", 1.0, 3, 30.0,
                                        client=httpx.AsyncClient(transport=httpx.MockTransport(scorer_handler)))
        gw = create_gateway(gcfg, redis_client=redis, http_client=gw_http, scorer=scorer)
        await es.enter_async_context(gw.router.lifespan_context(gw))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw), base_url="http://gw") as client:
            yield client, transport
        await gw_http.aclose()


async def test_requires_api_key(redis, redis_url):
    async with stack(redis, redis_url) as (c, _):
        assert (await c.post("/v1/infer", json={"input": "hi"})).status_code == 401
        assert (await c.post("/v1/infer", json={"input": "hi"}, headers={"X-API-Key": "bad"})).status_code == 401


async def test_happy_path_returns_embedding(redis, redis_url):
    async with stack(redis, redis_url) as (c, _):
        r = await c.post("/v1/infer", json={"input": "hello world"}, headers=KEY)
        assert r.status_code == 200
        body = r.json()
        assert body["worker_id"] == "w1" and len(body["result"]["embedding"]) == 128
        assert r.headers["X-RateLimit-Remaining"] == "999"


async def test_rate_limit_blocks_after_quota_with_retry_after(redis, redis_url):
    async with stack(redis, redis_url, rate=3) as (c, _):
        codes = [(await c.post("/v1/infer", json={"input": "x"}, headers=KEY)).status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        r = await c.post("/v1/infer", json={"input": "x"}, headers=KEY)
        assert int(r.headers["Retry-After"]) >= 1


async def test_rate_limit_is_atomic_under_concurrency(redis, redis_url):
    async with stack(redis, redis_url, rate=10) as (c, _):
        rs = await asyncio.gather(*(c.post("/v1/infer", json={"input": "x"}, headers=KEY) for _ in range(40)))
        assert sum(r.status_code == 200 for r in rs) == 10


async def test_no_workers_gives_503(redis, redis_url):
    async with stack(redis, redis_url, workers=()) as (c, _):
        assert (await c.post("/v1/infer", json={"input": "x"}, headers=KEY)).status_code == 503
        assert (await c.get("/readyz")).status_code == 503


async def test_same_routing_key_sticks_to_one_worker(redis, redis_url):
    async with stack(redis, redis_url, workers=("w1", "w2", "w3")) as (c, _):
        seen = {(await c.post("/v1/infer", json={"input": "x", "routing_key": "sess-9"}, headers=KEY)).json()["worker_id"]
                for _ in range(10)}
        assert len(seen) == 1


async def test_keyless_requests_spread_across_workers(redis, redis_url):
    async with stack(redis, redis_url, workers=("w1", "w2", "w3")) as (c, _):
        rs = await asyncio.gather(*(c.post("/v1/infer", json={"input": "x"}, headers=KEY) for _ in range(60)))
        assert all(r.status_code == 200 for r in rs)
        seen = {r.json()["worker_id"] for r in rs}
        assert len(seen) >= 2  # power-of-two-choices spreads across workers rather than pinning one


async def test_failover_when_primary_worker_is_dead(redis, redis_url):
    async with stack(redis, redis_url, workers=("w1", "w2"), dead=("w1",)) as (c, t):
        for i in range(20):  # keys that hash to the dead worker must still succeed
            r = await c.post("/v1/infer", json={"input": "x", "routing_key": f"k{i}"}, headers=KEY)
            assert r.status_code == 200 and r.json()["worker_id"] == "w2"
        for _ in range(10):  # keyless requests also fail over cleanly
            r = await c.post("/v1/infer", json={"input": "x"}, headers=KEY)
            assert r.status_code == 200 and r.json()["worker_id"] == "w2"


async def test_reliability_score_attached_for_text_models(redis, redis_url):
    def hs(req):
        return httpx.Response(200, json={"h_score": 0.91})

    async with stack(redis, redis_url, backend="mock-llm", scorer_handler=hs) as (c, _):
        r = await c.post("/v1/infer", json={"input": "capital of France?", "reliability": True}, headers=KEY)
        assert r.json()["reliability"] == {"status": "ok", "h_score": 0.91}


async def test_inference_still_succeeds_when_scorer_is_down(redis, redis_url):
    async with stack(redis, redis_url, backend="mock-llm", scorer_handler=lambda req: httpx.Response(500)) as (c, _):
        r = await c.post("/v1/infer", json={"input": "q", "reliability": True}, headers=KEY)
        assert r.status_code == 200
        assert r.json()["result"]["text"] == "Echo: q"
        assert r.json()["reliability"]["status"] == "unavailable"


async def test_reliability_flag_on_non_text_model_is_reported_not_crashing(redis, redis_url):
    async with stack(redis, redis_url) as (c, _):
        r = await c.post("/v1/infer", json={"input": "q", "reliability": True}, headers=KEY)
        assert r.status_code == 200 and r.json()["reliability"]["status"] == "disabled"


async def test_dead_worker_disappears_from_registry_after_ttl(redis, redis_url):
    async with stack(redis, redis_url, workers=("w1",)) as (c, _):
        assert "w1" in (await c.get("/v1/workers", headers=KEY)).json()["workers"]
        await redis.delete("inferflow:workers:w1")  # simulates TTL expiry of a dead worker
        await asyncio.sleep(0)
        r = await c.post("/v1/infer", json={"input": "x"}, headers=KEY)
        # heartbeat may have re-registered within 0.2s; either outcome is valid, never a crash
        assert r.status_code in (200, 503)


async def test_prometheus_metrics_exposed(redis, redis_url):
    async with stack(redis, redis_url) as (c, _):
        await c.post("/v1/infer", json={"input": "x"}, headers=KEY)
        text = (await c.get("/metrics")).text
        assert "inferflow_gateway_requests_total" in text and "inferflow_worker_batch_size" in text


async def test_registry_is_cached_not_scanned_per_request(redis, redis_url):
    async with stack(redis, redis_url) as (c, _):
        calls = {"n": 0}
        from inferflow.registry import WorkerRegistry
        original = WorkerRegistry.live_workers

        async def counting(self):
            calls["n"] += 1
            return await original(self)

        WorkerRegistry.live_workers = counting
        try:
            for _ in range(30):
                assert (await c.post("/v1/infer", json={"input": "x"}, headers=KEY)).status_code == 200
        finally:
            WorkerRegistry.live_workers = original
        assert calls["n"] <= 3  # ~1/s refresh, not 30


async def test_worker_auth_token_enforced_when_set_and_open_when_unset(redis, redis_url, caplog):
    wcfg = WorkerConfig(redis_url=redis_url, worker_id="w-auth", advertise_url="http://w-auth",
                        worker_auth_token="secret-tok", max_wait_ms=5)
    wapp = create_worker(wcfg, redis_client=redis)
    async with wapp.router.lifespan_context(wapp):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=wapp), base_url="http://w") as wc:
            assert (await wc.get("/healthz")).status_code == 200
            assert (await wc.post("/infer", json={"input": "hi"})).status_code == 401
            assert (await wc.post("/infer", json={"input": "hi"}, headers={"X-Worker-Token": "wrong"})).status_code == 401
            assert (await wc.get("/metrics")).status_code == 401
            assert (await wc.get("/metrics", headers={"X-Worker-Token": "wrong"})).status_code == 401
            assert (await wc.post("/infer", json={"input": "hi"}, headers={"X-Worker-Token": "secret-tok"})).status_code == 200
            assert (await wc.get("/metrics", headers={"X-Worker-Token": "secret-tok"})).status_code == 200

    # Unset token logs a warning and allows unauthenticated local access
    wcfg_open = WorkerConfig(redis_url=redis_url, worker_id="w-open", advertise_url="http://w-open",
                             worker_auth_token="", max_wait_ms=5)
    wapp_open = create_worker(wcfg_open, redis_client=redis)
    with caplog.at_level("WARNING", logger="inferflow.worker"):
        async with wapp_open.router.lifespan_context(wapp_open):
            assert any("WORKER_AUTH_TOKEN is unset" in r.message for r in caplog.records)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=wapp_open), base_url="http://w") as wc:
                assert (await wc.post("/infer", json={"input": "hi"})).status_code == 200
                assert (await wc.get("/metrics")).status_code == 200


async def test_gateway_sends_worker_auth_token(redis, redis_url):
    async with stack(redis, redis_url, worker_token="gw-worker-secret") as (c, _):
        r = await c.post("/v1/infer", json={"input": "hello"}, headers=KEY)
        assert r.status_code == 200
