import httpx
import pytest

from scout import config, jobs_api, llm, nodes
from scout.runner import run


def _client_factory(handler):
    real = httpx.Client
    return lambda **kw: real(transport=httpx.MockTransport(handler), **kw)


def test_infer_country_handles_cities_regions_states_and_countries(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_COUNTRY", "in")
    assert config.infer_country("Bangalore") == "in"
    assert config.infer_country("Bangalore, Karnataka, India") == "in"
    assert config.infer_country("London") == "gb"
    assert config.infer_country("Austin, TX") == "us"
    assert config.infer_country("San Francisco, CA") == "us"
    assert config.infer_country("Toronto, Canada") == "ca"
    assert config.infer_country("Munich, Germany") == "de"
    assert config.infer_country("Sydney") == "au"
    assert config.infer_country("UnknownCity") == "in"


def test_normalize_adzuna_where_strips_country():
    assert config.normalize_adzuna_where("India", "in") == ""
    assert config.normalize_adzuna_where("Bangalore, India", "in") == "Bangalore"
    assert config.normalize_adzuna_where("Austin, TX, USA", "us") == "Austin, TX"
    assert config.normalize_adzuna_where("United Kingdom", "gb") == ""


def test_fetch_adzuna_uses_normalized_where_and_country(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    seen = []

    def handler(req):
        seen.append((req.url.path, dict(req.url.params)))
        return httpx.Response(200, json={"count": 1, "results": [
            {"id": "1", "title": "Data Analyst", "company": {"display_name": "Co"},
             "location": {"display_name": "Bangalore"}, "description": "SQL Python"}
        ]})

    monkeypatch.setattr(httpx, "Client", _client_factory(handler))
    posts, _, errs = jobs_api.fetch_adzuna("Data Analyst", "Bangalore, India", "", 30, 1)
    assert not errs and len(posts) == 1
    assert "/in/search/1" in seen[0][0]
    assert seen[0][1]["where"] == "Bangalore"
    assert posts[0]["currency"] == "INR"

    seen.clear()
    jobs_api.fetch_adzuna("Data Analyst", "India", "in", 30, 1)
    assert "/in/search/1" in seen[0][0]
    assert "where" not in seen[0][1]


def test_enrich_postings_from_web_extracts_jsonld_and_handles_blocks(monkeypatch):
    html_jsonld = '''
    <html><head>
    <script type="application/ld+json">
    {"@context":"https://schema.org","@type":"JobPosting","description":"<p>We need SQL, Python, dbt, and Airflow experience.</p><p>Build scalable analytics pipelines and dashboards across PostgreSQL and BigQuery for product teams.</p>"}
    </script></head><body></body></html>'''
    html_body = '<html><body><section class="adp-body"><p>' + ("Full description with Kubernetes, Terraform, and AWS skills. " * 4) + '</p></section></body></html>'

    def handler(req):
        if "job1" in str(req.url):
            return httpx.Response(200, text=html_jsonld)
        if "job2" in str(req.url):
            return httpx.Response(200, text=html_body)
        return httpx.Response(403, text="Forbidden")

    monkeypatch.setattr(httpx, "Client", _client_factory(handler))
    postings = [
        {"id": "1", "description": "Short snippet", "description_source": "api_snippet", "url": "https://example.com/job1"},
        {"id": "2", "description": "Short snippet", "description_source": "api_snippet", "url": "https://example.com/job2"},
        {"id": "3", "description": "Original snippet kept", "description_source": "api_snippet", "url": "https://example.com/job3"},
    ]
    out, count = jobs_api.enrich_postings_from_web(postings, max_postings=10)
    assert count == 2
    assert out[0]["description_source"] == "website" and "Airflow" in out[0]["description"]
    assert out[1]["description_source"] == "website" and "Kubernetes" in out[1]["description"]
    assert out[2]["description_source"] == "api_snippet" and out[2]["description"] == "Original snippet kept"


def test_normalize_model_spec_infers_google_genai(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    assert llm._normalize_model_spec("gemini-3.5-flash-lite") == "google_genai:gemini-3.5-flash-lite"
    assert llm._normalize_model_spec("google_genai:gemini-2.5-flash") == "google_genai:gemini-2.5-flash"
    assert llm._normalize_model_spec("claude-sonnet-5-5") == "anthropic:claude-sonnet-5-5"


def test_plan_search_respects_region_and_explicit_country_offline(monkeypatch):
    monkeypatch.setattr(config, "OFFLINE", True)
    monkeypatch.setattr(config, "JOBS_PROVIDER", "mock")
    monkeypatch.setattr(config, "ADZUNA_COUNTRY", "gb")
    llm.set_llm(None)

    res_in = run("Data Analyst, Bangalore", lambda p: None)
    assert res_in["plan"]["country"] == "in"
    assert res_in["plan"]["currency"] == "INR"

    res_explicit = run("Data Analyst, Anywhere", lambda p: None, country="de")
    assert res_explicit["plan"]["country"] == "de"
    assert res_explicit["plan"]["currency"] == "EUR"
