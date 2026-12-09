"""Environment-driven configuration shared by gateway and worker."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from urllib.parse import urlparse

VALID_REDIS_SCHEMES = ("redis", "rediss", "unix")


def _is_production() -> bool:
    return (
        os.getenv("VERCEL_ENV", "").strip().lower() == "production"
        or os.getenv("INFERFLOW_ENV", "").strip().lower() == "production"
    )


def validate_redis_url(raw: str | None, *, require_explicit: bool = False) -> str:
    """Validate and normalize REDIS_URL without exposing credentials in errors."""
    if raw is None:
        if require_explicit:
            raise ValueError(
                "REDIS_URL environment variable is required in production "
                "(expected redis://, rediss://, or unix://)"
            )
        return "redis://localhost:6379/0"

    url = raw.strip()
    if not url:
        raise ValueError(
            "REDIS_URL must not be empty "
            "(expected redis://, rediss://, or unix://)"
        )

    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in VALID_REDIS_SCHEMES:
        raise ValueError(
            "Invalid REDIS_URL scheme: must start with redis://, rediss://, or unix:// "
            "(for Upstash, use the rediss:// TCP URL, not the https:// REST URL)"
        )
    if scheme in ("redis", "rediss") and not parsed.hostname:
        raise ValueError("Invalid REDIS_URL: missing Redis host")
    return url


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _parse_api_keys(raw: str) -> dict[str, str]:
    """'key1:alice,key2:bob' -> {'key1': 'alice', 'key2': 'bob'}"""
    keys: dict[str, str] = {}
    for item in filter(None, (p.strip() for p in raw.split(","))):
        key, _, name = item.partition(":")
        keys[key] = name or key[:6]
    return keys


@dataclass(frozen=True)
class GatewayConfig:
    redis_url: str = field(
        default_factory=lambda: validate_redis_url(os.getenv("REDIS_URL"), require_explicit=_is_production())
    )
    api_keys: dict[str, str] = field(
        default_factory=lambda: _parse_api_keys(os.getenv("API_KEYS", "dev-key:dev"))
    )
    rate_limit: int = field(default_factory=lambda: _env_int("RATE_LIMIT", 60))
    rate_window_s: int = field(default_factory=lambda: _env_int("RATE_WINDOW_S", 60))
    upstream_timeout_s: float = field(default_factory=lambda: _env_float("UPSTREAM_TIMEOUT_S", 10.0))
    virtual_nodes: int = field(default_factory=lambda: _env_int("VIRTUAL_NODES", 100))
    registry_refresh_s: float = field(default_factory=lambda: _env_float("REGISTRY_REFRESH_S", 1.0))
    worker_auth_token: str = field(default_factory=lambda: os.getenv("WORKER_AUTH_TOKEN", ""))
    # HalluciSense reliability scoring (optional)
    hallucisense_url: str = field(default_factory=lambda: os.getenv("HALLUCISENSE_URL", ""))
    hallucisense_path: str = field(default_factory=lambda: os.getenv("HALLUCISENSE_PATH", "/api/score"))
    hallucisense_api_key: str = field(default_factory=lambda: os.getenv("HALLUCISENSE_API_KEY", ""))
    scorer_timeout_s: float = field(default_factory=lambda: _env_float("SCORER_TIMEOUT_S", 3.0))
    scorer_breaker_threshold: int = field(default_factory=lambda: _env_int("SCORER_BREAKER_THRESHOLD", 5))
    scorer_breaker_cooldown_s: float = field(default_factory=lambda: _env_float("SCORER_BREAKER_COOLDOWN_S", 30.0))

    def __post_init__(self) -> None:
        object.__setattr__(self, "redis_url", validate_redis_url(self.redis_url))


@dataclass(frozen=True)
class WorkerConfig:
    redis_url: str = field(
        default_factory=lambda: validate_redis_url(os.getenv("REDIS_URL"), require_explicit=_is_production())
    )
    worker_id: str = field(default_factory=lambda: os.getenv("WORKER_ID", os.getenv("HOSTNAME", "worker-1")))
    advertise_url: str = field(default_factory=lambda: os.getenv("ADVERTISE_URL", "http://localhost:8001"))
    model_backend: str = field(default_factory=lambda: os.getenv("MODEL_BACKEND", "hash-embed"))
    model_path: str = field(default_factory=lambda: os.getenv("MODEL_PATH", ""))
    max_batch_size: int = field(default_factory=lambda: _env_int("MAX_BATCH_SIZE", 16))
    max_wait_ms: float = field(default_factory=lambda: _env_float("MAX_WAIT_MS", 10.0))
    max_queue_size: int = field(default_factory=lambda: _env_int("MAX_QUEUE_SIZE", 1000))
    heartbeat_interval_s: float = field(default_factory=lambda: _env_float("HEARTBEAT_INTERVAL_S", 3.0))
    heartbeat_ttl_s: int = field(default_factory=lambda: _env_int("HEARTBEAT_TTL_S", 10))
    worker_auth_token: str = field(default_factory=lambda: os.getenv("WORKER_AUTH_TOKEN", ""))

    def __post_init__(self) -> None:
        object.__setattr__(self, "redis_url", validate_redis_url(self.redis_url))
