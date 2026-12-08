import httpx
import pytest

from inferflow.gateway.scorer import HalluciSenseScorer


def make(handler, **kw):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return HalluciSenseScorer("http://hs", "/api/score", "", 1.0, kw.get("threshold", 3), kw.get("cooldown", 30.0), client=client)


async def test_disabled_without_url():
    s = HalluciSenseScorer("", "/x", "", 1.0, 3, 30.0)
    assert (await s.score("p", "r")).status == "disabled"
    await s.aclose()


async def test_ok_score_is_returned():
    s = make(lambda req: httpx.Response(200, json={"h_score": 0.87}))
    r = await s.score("p", "r")
    assert (r.status, r.h_score) == ("ok", 0.87)


async def test_failure_degrades_instead_of_raising():
    s = make(lambda req: httpx.Response(500))
    r = await s.score("p", "r")
    assert r.status == "unavailable" and r.h_score is None


async def test_circuit_opens_after_threshold_then_skips_calls():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(500)

    s = make(handler, threshold=3)
    for _ in range(3):
        await s.score("p", "r")
    assert len(calls) == 3
    r = await s.score("p", "r")  # breaker open: no network call
    assert len(calls) == 3 and r.detail == "scorer circuit open"


async def test_breaker_recovers_after_cooldown():
    state = {"fail": True}
    s = make(lambda req: httpx.Response(500) if state["fail"] else httpx.Response(200, json={"score": 0.5}),
             threshold=1, cooldown=0.0)
    await s.score("p", "r")
    state["fail"] = False
    assert (await s.score("p", "r")).status == "ok"


async def test_missing_score_field_fails_loudly():
    with pytest.raises(KeyError, match="no score field"):
        HalluciSenseScorer._extract_score({"unexpected": 0.9})

    s = make(lambda req: httpx.Response(200, json={"unexpected": 0.9}))
    r = await s.score("p", "r")
    assert r.status == "unavailable" and r.h_score is None and r.detail == "KeyError"
