"""HalluciSense reliability scorer.

Calls a HalluciSense deployment to score a (prompt, response) pair, with:
  * a hard timeout (scoring must never make inference slower than it can afford),
  * a circuit breaker (stop calling a failing scorer for a cooldown period),
  * graceful degradation (the inference result is still returned, marked unscored).

NOTE: the request/response contract below is an adapter. Point HALLUCISENSE_URL /
HALLUCISENSE_PATH at your deployment and adjust `_build_payload` / `_extract_score`
to match your real API.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from .. import metrics


@dataclass
class Reliability:
    status: str  # "ok" | "unavailable" | "disabled"
    h_score: float | None = None
    detail: str | None = None

    def as_dict(self) -> dict:
        out: dict = {"status": self.status, "h_score": self.h_score}
        if self.detail:
            out["detail"] = self.detail
        return out


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown_s: float) -> None:
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.failures = 0
        self.opened_at: float | None = None

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        if time.monotonic() - self.opened_at >= self.cooldown_s:
            return True  # half-open: let one probe through
        return False

    def success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = time.monotonic()


class HalluciSenseScorer:
    def __init__(self, base_url: str, path: str, api_key: str, timeout_s: float,
                 breaker_threshold: int, breaker_cooldown_s: float, client: httpx.AsyncClient | None = None) -> None:
        self.enabled = bool(base_url)
        self.url = base_url.rstrip("/") + path
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout_s = timeout_s
        self.breaker = CircuitBreaker(breaker_threshold, breaker_cooldown_s)
        self._client = client or httpx.AsyncClient()
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # TODO: verify _build_payload and _extract_score against a real HalluciSense deployment
    @staticmethod
    def _build_payload(prompt: str, response: str) -> dict:
        return {"prompt": prompt, "response": response}

    @staticmethod
    def _extract_score(body: dict) -> float:
        for key in ("h_score", "hScore", "score"):
            if key in body:
                return float(body[key])
        raise KeyError("no score field in scorer response")

    async def score(self, prompt: str, response: str) -> Reliability:
        if not self.enabled:
            return Reliability("disabled", detail="HALLUCISENSE_URL not configured")
        if not self.breaker.allow():
            metrics.SCORER_REQUESTS.labels("circuit_open").inc()
            return Reliability("unavailable", detail="scorer circuit open")
        started = time.perf_counter()
        try:
            r = await self._client.post(self.url, json=self._build_payload(prompt, response),
                                        headers=self.headers, timeout=self.timeout_s)
            r.raise_for_status()
            score = self._extract_score(r.json())
        except Exception as exc:
            self.breaker.failure()
            metrics.SCORER_REQUESTS.labels("error").inc()
            return Reliability("unavailable", detail=type(exc).__name__)
        finally:
            metrics.SCORER_LATENCY.observe(time.perf_counter() - started)
        self.breaker.success()
        metrics.SCORER_REQUESTS.labels("ok").inc()
        metrics.SCORER_H_SCORE.observe(min(max(score, 0.0), 1.0))
        return Reliability("ok", h_score=score)
