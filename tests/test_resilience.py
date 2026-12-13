import httpx
import pytest
from langchain_core.runnables import RunnableLambda

from scout import config, jobs_api, llm
from scout.schemas import SkillBatch


def _client_factory(handler):
    real = httpx.Client
    return lambda **kw: real(transport=httpx.MockTransport(handler), **kw)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "x"); monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    monkeypatch.setattr(jobs_api, "_sleep", lambda s: None)
    monkeypatch.setattr(config, "JOBS_PROVIDER", "adzuna")
    llm.set_llm(None)


def _page(n, start=0):
    return {"count": 500, "results": [{"id": start + i, "title": f"<strong>Data</strong> Analyst {i}", "company": {"display_name": "Co"},
            "location": {"display_name": "Pune"}, "salary_min": 100000, "salary_max": 120000, "salary_is_predicted": "1",
            "created": "2026-12-01T00:00:00Z", "description": "SQL"} for i in range(n)]}


def test_retries_429_then_succeeds_and_cleans_html(monkeypatch):
    calls = {"n": 0}
    def handler(req):
        calls["n"] += 1
        return httpx.Response(429, headers={"Retry-After": "1"}) if calls["n"] < 3 else httpx.Response(200, json=_page(3))
    monkeypatch.setattr(httpx, "Client", _client_factory(handler))
    posts, total, errs = jobs_api.fetch_adzuna("Data Analyst", "Pune", "in", 30, 1)
    assert calls["n"] == 3 and len(posts) == 3 and posts[0]["title"].startswith("Data Analyst")
    assert posts[0]["salary_predicted"] is True and posts[0]["currency"] == "INR"


def test_later_page_failure_keeps_earlier_pages(monkeypatch):
    def handler(req):
        return httpx.Response(200, json=_page(50)) if req.url.path.endswith("/1") else httpx.Response(500)
    monkeypatch.setattr(httpx, "Client", _client_factory(handler))
    posts, _, errs = jobs_api.fetch_adzuna("Data Analyst", "Pune", "in", 30, 3)
    assert len(posts) == 50 and errs and "page 2" in errs[0]


def test_bad_credentials_fail_fast_and_tool_returns_error_not_exception(monkeypatch):
    monkeypatch.setattr(httpx, "Client", _client_factory(lambda r: httpx.Response(401)))
    content, artifact = jobs_api.search_jobs.func("Data Analyst", "Pune", "in")
    assert content.startswith("ERROR") and artifact == []


def test_timeouts_exhaust_retries_cleanly(monkeypatch):
    def handler(req):
        raise httpx.ConnectTimeout("t")
    monkeypatch.setattr(httpx, "Client", _client_factory(handler))
    with pytest.raises(jobs_api.JobsAPIError):
        jobs_api.fetch_adzuna("x", "y", "in", 30, 1)


class Flaky:
    """Fails N times with malformed output, then returns a valid object."""
    def __init__(self, fails): self.fails, self.calls = fails, 0
    def with_structured_output(self, schema):
        def f(_):
            self.calls += 1
            if self.calls <= self.fails: return {"items": "garbage"}     # fails pydantic validation
            return schema(items=[])
        return RunnableLambda(f)


def test_malformed_output_is_retried(monkeypatch):
    f = Flaky(2); llm.set_llm(f)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert llm.structured_call(SkillBatch, "s", "i", {}).items == [] and f.calls == 3


def test_fallback_model_used_when_primary_keeps_failing(monkeypatch):
    primary, backup = Flaky(99), Flaky(0)
    llm.set_llm(primary)
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(llm, "_fallback_llm", lambda: backup)
    assert llm.structured_call(SkillBatch, "s", "i", {}).items == [] and backup.calls == 1
