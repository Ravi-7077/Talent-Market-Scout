"""Jobs data access. The Adzuna API is exposed to the model as a LangChain @tool.

Failure handling: 429/5xx/timeouts are retried with exponential backoff (honouring Retry-After);
auth/4xx errors fail fast; a failure on page N keeps pages 1..N-1. The tool never raises into the
graph: it returns an ERROR string for the model and an empty artifact."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
import os
import re
import time

import httpx
from langchain_core.tools import tool

from . import config

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
_sleep = time.sleep  # patched in tests


class JobsAPIError(Exception):
    pass


def _clean(s: str | None) -> str:
    txt = re.sub(r"</?(?:p|br|li|div|h[1-6]|tr|td|th|ul|ol|section|article)\b[^>]*>", " ", s or "", flags=re.I)
    txt = re.sub(r"<[^>]+>", "", txt)
    return re.sub(r"\s+", " ", html.unescape(txt)).strip()


def normalise(raw: dict, currency: str) -> dict:
    """Map an Adzuna result to our flat posting schema (also used for mock data)."""
    return {
        "id": str(raw.get("id")),
        "title": _clean(raw.get("title")),
        "company": _clean((raw.get("company") or {}).get("display_name")) or "Unknown",
        "location": _clean((raw.get("location") or {}).get("display_name")),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "created": raw.get("created"),
        "description": _clean(raw.get("description")),
        "description_source": "api_snippet",
        "url": raw.get("redirect_url"),
        "contract_time": raw.get("contract_time"),
        "currency": currency,
    }


def _get(client: httpx.Client, url: str, params: dict) -> dict:
    last = "unknown error"
    for attempt in range(4):
        try:
            r = client.get(url, params=params)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                try:
                    wait = float(r.headers.get("Retry-After", 2 ** attempt))
                except ValueError:
                    wait = 2 ** attempt
                _sleep(min(wait, 20))
                continue
            if r.status_code in (401, 403):
                raise JobsAPIError(f"Adzuna rejected the credentials (HTTP {r.status_code}); check ADZUNA_APP_ID/KEY")
            if r.status_code >= 400:
                raise JobsAPIError(f"Adzuna request failed: HTTP {r.status_code}")
            return r.json()
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last = f"{type(e).__name__}"
            _sleep(2 ** attempt)
    raise JobsAPIError(f"Adzuna unavailable after retries ({last})")


def _resolve_country(country: str, where: str) -> str:
    c = (country or "").lower().strip()
    if c in config.COUNTRY_CURRENCY:
        return c
    return config.infer_country(where, default=config.ADZUNA_COUNTRY)


def fetch_adzuna(what: str, where: str, country: str, max_days_old: int, max_pages: int) -> tuple[list[dict], int, list[str]]:
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not (app_id and app_key):
        raise JobsAPIError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set")
    country = _resolve_country(country, where)
    where_clean = config.normalize_adzuna_where(where, country)
    currency = config.COUNTRY_CURRENCY.get(country, "")
    results, errors, total = [], [], 0
    with httpx.Client(timeout=15) as client:
        for page in range(1, max_pages + 1):
            params = {"app_id": app_id, "app_key": app_key, "results_per_page": config.PAGE_SIZE,
                      "what": what, "max_days_old": max_days_old, "sort_by": "date",
                      "content-type": "application/json"}
            if where_clean:
                params["where"] = where_clean
            try:
                data = _get(client, ADZUNA_URL.format(country=country, page=page), params)
            except JobsAPIError as e:
                if page == 1 and not results:
                    raise
                errors.append(f"page {page}: {e}")
                break
            total = data.get("count", total)
            batch = data.get("results", [])
            results += [normalise(r, currency) for r in batch]
            if len(batch) < config.PAGE_SIZE:
                break
    return results, total, errors


def _extract_web_description(page_html: str) -> str:
    """Extract the full job description from an Adzuna or standard JobPosting HTML page."""
    for block in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', page_html, flags=re.S | re.I):
        try:
            parsed = json.loads(block)
        except Exception:
            continue
        items = parsed if isinstance(parsed, list) else [parsed]
        for item in items:
            if isinstance(item, dict) and item.get("@type") == "JobPosting" and item.get("description"):
                text = _clean(str(item["description"]))
                if text:
                    return text
    for pat in (
        r'<section[^>]*class=["\'][^"\']*adp-body[^"\']*["\'][^>]*>(.*?)</section>',
        r'<div[^>]*class=["\'][^"\']*job[-_]description[^"\']*["\'][^>]*>(.*?)</div>',
    ):
        m = re.search(pat, page_html, flags=re.S | re.I)
        if m:
            text = _clean(m.group(1))
            if len(text) > 100:
                return text
    return ""


def fetch_posting_description(client: httpx.Client, url: str) -> str:
    """Fetch full job description directly from the posting URL. Returns '' if unavailable or blocked."""
    if not url or not url.startswith(("http://", "https://")):
        return ""
    try:
        r = client.get(url, follow_redirects=True, timeout=8)
        if r.status_code != 200 or not r.text:
            return ""
        return _extract_web_description(r.text)
    except Exception:
        return ""


def enrich_postings_from_web(postings: list[dict], max_postings: int | None = None, max_workers: int = 8) -> tuple[list[dict], int]:
    """Fetch full descriptions directly from posting website URLs when API descriptions are truncated."""
    limit = config.MAX_ENRICH_POSTINGS if max_postings is None else max_postings
    if limit <= 0 or not postings:
        return postings, 0
    targets = [p for p in postings if p.get("url") and len(p.get("description", "")) <= 550][:limit]
    if not targets:
        return postings, 0
    enriched = 0
    with httpx.Client(timeout=8, follow_redirects=True) as client:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(targets))) as pool:
            futs = {pool.submit(fetch_posting_description, client, p["url"]): p for p in targets}
            for fut in as_completed(futs):
                p = futs[fut]
                try:
                    full = fut.result()
                except Exception:
                    full = ""
                if full and len(full) > len(p.get("description", "")) + 100:
                    p["description"] = full
                    p["description_source"] = "website"
                    enriched += 1
    return postings, enriched


@tool(response_format="content_and_artifact")
def search_jobs(what: str, where: str, country: str, max_days_old: int = 30, max_pages: int = 2):
    """Search live job postings.

    Args:
        what: job title or keywords, e.g. 'Data Analyst'.
        where: location text such as a city or state, e.g. 'Bangalore'. Empty string = whole country.
        country: 2-letter country code (in, us, gb, au, ca, de, fr, sg ...).
        max_days_old: only postings newer than this many days.
        max_pages: pages of 50 postings to pull (1-6). Use more pages for broad, high-volume roles.
    Returns a short summary; the full postings are attached out-of-band for the agent.
    """
    max_pages = max(1, min(int(max_pages), 6))
    country = _resolve_country(country, where)
    try:
        if config.JOBS_PROVIDER == "mock":
            from .mock_jobs import generate
            cur = config.COUNTRY_CURRENCY.get(country, "")
            raw = generate(what, where, country, max_days_old, max_pages)
            postings, total, errors = [normalise(r, cur) for r in raw], len(raw), []
        else:
            postings, total, errors = fetch_adzuna(what, where, country, max_days_old, max_pages)
    except JobsAPIError as e:
        return f"ERROR: {e}", []
    note = f" Partial results ({'; '.join(errors)})." if errors else ""
    return f"Fetched {len(postings)} postings for '{what}' in '{where or country}' ({total} available).{note}", postings
