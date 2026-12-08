"""Tests for Redis URL validation, production safeguards, and Vercel gateway entrypoint."""
import httpx
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from inferflow.config import GatewayConfig, validate_redis_url
from inferflow.gateway.app import create_app


def test_validate_redis_url_accepts_valid_schemes_and_strips_whitespace():
    assert validate_redis_url("  rediss://default:secret@example.upstash.io:6379  ") == (
        "rediss://default:secret@example.upstash.io:6379"
    )
    assert validate_redis_url("redis://localhost:6379/0") == "redis://localhost:6379/0"
    assert validate_redis_url("unix:///tmp/redis.sock") == "unix:///tmp/redis.sock"


def test_validate_redis_url_dev_default_vs_production_required(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("VERCEL_ENV", raising=False)
    monkeypatch.delenv("INFERFLOW_ENV", raising=False)
    assert GatewayConfig().redis_url == "redis://localhost:6379/0"

    monkeypatch.setenv("VERCEL_ENV", "production")
    with pytest.raises(ValueError, match="REDIS_URL environment variable is required"):
        GatewayConfig()

    monkeypatch.delenv("VERCEL_ENV", raising=False)
    monkeypatch.setenv("INFERFLOW_ENV", "production")
    with pytest.raises(ValueError, match="REDIS_URL environment variable is required"):
        GatewayConfig()


def test_validate_redis_url_rejects_empty_and_malformed_without_leaking_secrets():
    with pytest.raises(ValueError, match="must not be empty"):
        GatewayConfig(redis_url="   ")

    with pytest.raises(ValueError, match="Invalid REDIS_URL scheme") as exc_info:
        GatewayConfig(redis_url="https://default:super-secret-token@example.upstash.io")
    assert "super-secret-token" not in str(exc_info.value)

    with pytest.raises(ValueError, match="missing Redis host"):
        GatewayConfig(redis_url="rediss://")


def test_vercel_entrypoint_and_httpx_import():
    import httpx as httpx_mod
    from api.index import app

    assert httpx_mod.__version__
    assert app.title == "InferFlow Gateway"


async def test_healthz_works_and_redis_errors_return_503():
    class BrokenRedis:
        async def ping(self):
            raise RedisConnectionError("down")

        async def eval(self, *args, **kwargs):
            raise RedisConnectionError("down")

        def register_script(self, script):
            async def _run(*args, **kwargs):
                raise RedisConnectionError("down")
            return _run

        async def scan_iter(self, *args, **kwargs):
            raise RedisConnectionError("down")
            yield  # pragma: no cover

        async def aclose(self):
            pass

    cfg = GatewayConfig(redis_url="rediss://default:pw@example.upstash.io:6379", api_keys={"k1": "alice"})
    app = create_app(cfg, redis_client=BrokenRedis())
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
            assert (await c.get("/")).status_code == 200
            assert (await c.get("/healthz")).status_code == 200
            assert (await c.get("/readyz")).status_code == 503
            assert (await c.get("/v1/workers", headers={"X-API-Key": "k1"})).status_code == 503
            assert (await c.post("/v1/infer", json={"input": "hi"}, headers={"X-API-Key": "k1"})).status_code == 503
