# Talent Market Scout — Technical Write-Up

**Talent Market Scout** is a human-in-the-loop **LangGraph** agent that turns a natural-language hiring request (e.g. `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into an evidence-backed talent market brief with verified metrics, confidence tags, a recommended title/salary band, and lead skills. Output is validated against a strict Pydantic schema ([`Brief`](../scout/schemas.py)) and rendered to JSON and Markdown.

---

## Architecture

### Graph Overview

The workflow is compiled in [`scout/graph.py`](../scout/graph.py) as an explicit `StateGraph` over a typed [`ScoutState`](../scout/state.py) (`TypedDict`), checkpointed with `MemorySaver`:

```mermaid
flowchart TD
    START([START]) --> assess
    assess -->|"clear"| plan
    assess -->|"unclear (rounds < 2)"| clarify["clarify (interrupt)"]
    clarify --> assess
    plan -->|"require_plan_approval=True"| approve_plan["approve_plan (interrupt)"]
    plan -->|"require_plan_approval=False"| fetch
    approve_plan --> fetch
    fetch -->|"relevant < 15 & retries < 2"| broaden
    broaden --> fetch
    fetch -->|"relevant >= 15 or retries = 2"| prepare_analysis
    prepare_analysis -->|"Send x N batches (size 40)"| extract_skills["extract_skills (parallel)"]
    prepare_analysis -->|"0 postings"| aggregate
    extract_skills --> aggregate
    aggregate --> write_brief
    write_brief --> END([END])
```

### Design Principle: Strict Split of Labour

The central architectural rule is **the LLM never computes a number**:

| Handled deterministically in code ([`analytics.py`](../scout/analytics.py), [`brief.py`](../scout/brief.py)) | Handled by the LLM ([`nodes.py`](../scout/nodes.py), [`prompts.py`](../scout/prompts.py)) |
|---|---|
| Deduplication, title-token relevance filtering, seniority title filtering | Request triage & targeted clarifying questions (`ClarityCheck`) |
| Country/region inference & Adzuna `where` normalization | Search planning: title variants & broader fallbacks (`SearchPlan`) |
| Salary annualisation, predicted-pay exclusion, quartiles (`p25`/`median`/`p75`), `5×` outlier removal | Tool calling (`search_jobs` with code-enforced guardrails) |
| Employer concentration, posting age/recency, skill canonicalisation & per-posting counting | Extracting raw skill names from posting text (`SkillBatch`) |
| Rule-based confidence tags, salary band assembly, numeric grounding verification | Writing narrative `summary`, `recommended_title`, `lead_skills`, and `outlook` (`BriefDraft`) |

Every computed figure carries `evidence_job_ids` back to the underlying postings. After [`write_brief`](../scout/nodes.py) receives [`BriefDraft`](../scout/schemas.py), [`numbers_grounded`](../scout/brief.py) extracts all multi-digit and decimal numeric tokens from the LLM text and checks them against `stats`. If any ungrounded number appears, the agent retries once with explicit feedback and otherwise falls back to [`template_draft`](../scout/brief.py).

### State & Reducers ([`scout/state.py`](../scout/state.py))

* **Append reducers (`Annotated[list[...], operator.add]`):** `qa`, `assumptions`, `warnings`, `api_errors`, and `skill_rows` (critical for merging parallel `Send` branches from `extract_skills`).
* **Last-write-wins:** `raw_request`, `require_plan_approval`, `country`, `fetch_full_descriptions`, `request`, `is_clear`, `pending_questions`, `clarify_rounds`, `plan`, `retries`, `postings`, `raw_fetched`, `relevant_count`, `relevant`, `stats`, `brief`, and `brief_markdown`.

### Node-by-Node Execution ([`scout/nodes.py`](../scout/nodes.py))

1. **`assess` → `route_after_assess`:** Parses `raw_request` + `qa` via `structured_call(ClarityCheck, ...)`. Sets `is_clear=False` only when ambiguity materially changes the search (multi-discipline titles like `"Engineer"`, missing role/location, or a whole state/country when a metro area is plausible). Falls back to heuristic comma-splitting if the LLM is unavailable.
2. **`plan` (`plan_search`) → `route_after_plan`:** Generates a `SearchPlan` (1–4 `title_variants`, `broader_title_variants`, `location`, `broader_location`, `country`, `max_days_old`, `target_postings`). Country selection follows explicit precedence: explicit `--country`/UI override → unambiguous location match via [`infer_country`](../scout/config.py) → LLM plan → `ADZUNA_COUNTRY` from `.env`.
3. **`fetch` → `route_enough` → `broaden`:**
   * `fetch` binds [`search_jobs`](../scout/jobs_api.py) (`@tool(response_format="content_and_artifact")`) to the LLM. Using `content_and_artifact` keeps hundreds of raw postings out of the model's context while returning a one-line summary to the model. Code caps calls at `MAX_TOOL_CALLS = 6`, enforces `country`, `max_days_old`, and `1–6` pages (`50` results/page), and falls back to `_default_calls(plan)` if the LLM emits no tool calls.
   * [`fetch_adzuna`](../scout/jobs_api.py) strips redundant trailing country suffixes (`"Bangalore, India"` → `where="Bangalore"`) and omits `where` for country-wide queries (`"India"` → whole `in` market).
   * If `relevant_count < MIN_RELEVANT` (`15`), `broaden` runs up to `MAX_RETRIES = 2` times: retry #1 adds `broader_title_variants` and widens `max_days_old` to `60`; retry #2 widens `max_days_old` to `90` and swaps `location` to `broader_location` (`widened=True`).
4. **`prepare_analysis` → `fan_out` → `extract_skills` (parallel) → `aggregate`:**
   * Filters by seniority only when `>= MIN_RELEVANT` postings match (otherwise warns and keeps all relevant roles), sorts newest-first, and caps at `MAX_ANALYSE = 600`.
   * Calls [`enrich_postings_from_web`](../scout/jobs_api.py) (up to `MAX_ENRICH_POSTINGS = 80` concurrent fetches via `ThreadPoolExecutor`) to pull full descriptions directly from posting URLs (`JSON-LD JobPosting` schema or HTML body), overcoming Adzuna's ~500-character API snippet limit.
   * `fan_out` dispatches parallel `extract_skills` tasks via LangGraph `Send` in batches of `BATCH_SIZE = 40` (reading up to 3,500 chars per posting). Missing/failed postings fall back per-item to [`lexicon_skills`](../scout/analytics.py).
   * `aggregate` runs `market_stats`, `count_skills` (canonicalising aliases like `Postgres`/`psql` → `PostgreSQL` and counting once per posting), and `build_display`.
5. **`write_brief`:** Produces `_insufficient` if `n_relevant == 0`; otherwise generates `BriefDraft`, verifies numeric grounding, assembles `Brief` with deterministic `Insight` items and confidence tags, and renders Markdown.

### Reliability & Resilience Stack

* **LLM stack ([`scout/llm.py`](../scout/llm.py)):** Normalizes bare model names (e.g. `gemini-*` → `google_genai:gemini-*` when `GOOGLE_API_KEY` is present), validates Pydantic output, retries 3 times with exponential jitter, optionally falls back to `SCOUT_FALLBACK_MODEL`, and degrades to node-level deterministic fallbacks if all LLM calls fail.
* **HTTP/API stack ([`scout/jobs_api.py`](../scout/jobs_api.py)):** Retries `429`/`5xx`/transport errors up to 4 times honouring `Retry-After`, fails fast on `401`/`403`, preserves pages `1..N-1` if page `N` errors, and safely skips blocked/unreachable posting URLs during web enrichment.
* **Runtime compatibility ([`scout/__init__.py`](../scout/__init__.py)):** Provides a pure-Python `json` fallback shim for `meteorjson` if OS Application Control blocks its native `.pyd` DLL (since `scout` only runs LangGraph locally and never uses `langgraph_sdk`'s remote HTTP client).

---

## Human-in-the-Loop

The graph implements two `interrupt()`-based checkpoints via [`runner.run`](../scout/runner.py), shared across the CLI ([`scout/cli.py`](../scout/cli.py)), the Streamlit web UI ([`app.py`](../app.py)), and automated tests:

1. **Clarification Pause (`clarify`)**
   * **Trigger:** `assess` sets `is_clear=False` with 1–3 short questions when an ambiguity would materially alter the search (e.g., `"Engineer, Texas"` → discipline + city/metro). Clear requests such as `"Data Analyst, Bangalore"` bypass this pause completely.
   * **Mechanism:** `clarify` calls `interrupt({"type": "clarify", "questions": questions})`, pausing execution and persisting state in `MemorySaver` under `thread_id`. On `Command(resume=answers)`, LangGraph restarts `clarify` from the top, where `interrupt()` returns the user's answers. No side effects exist before `interrupt()`, making re-execution idempotent.
   * **Loop & Vague-Answer Guard:** Answers are appended to `qa`, `clarify_rounds` increments, and execution loops back to `assess` so the LLM can re-evaluate with full context. Once `clarify_rounds >= MAX_CLARIFY_ROUNDS (2)`, `assess` stops asking, records explicit assumptions, and proceeds to `plan`.

2. **Optional Search Plan Approval (`approve_plan`)**
   * **Trigger:** Enabled via `--approve-plan` (CLI) or the approval checkbox (Streamlit UI), setting `require_plan_approval=True`.
   * **Mechanism:** Calls `interrupt({"type": "approve_plan", "plan": state["plan"]})` **before any external job search call runs**. Users can approve as-is or edit `_EDITABLE` fields (`title_variants`, `location`, `country`, `max_days_old`, `target_postings`, `broader_location`). Edits are re-validated with `SearchPlan.model_validate` (updating `currency` if `country` changed) and logged in `assumptions`.

---

## Failure Modes (Honest Assessment)

* **Heuristic title-token relevance & seniority filtering:** `relevance_score` checks core token overlap (`>= 0.66`, ignoring seniority words). Unconventional job titles (e.g. `"Insights Ninja"`) can be dropped, while near-misses sharing 2/3 tokens can slip in. Seniority filtering similarly depends on title keywords (`senior`, `lead`, `junior`, etc.).
* **Direct website enrichment is best-effort:** Although Adzuna detail URLs frequently expose full `JSON-LD JobPosting` descriptions (e.g. 43/43 enriched in live Bangalore runs and 49/57 in Austin runs), external redirects or strict anti-bot/403 responses fall back to Adzuna's ~500-character snippet without bypassing blocks. If median description length remains `<= 550`, skill counts under-count late-mentioned tools and confidence is capped at `Medium`.
* **Salary period inference is magnitude-based:** [`annualise`](../scout/analytics.py) infers hourly vs. monthly vs. annual pay using currency thresholds (`< 200` hourly, `< 12,000` monthly by default; `< 2,000` hourly, `< 60,000` monthly for `INR`). Edge values near thresholds (e.g. high monthly stipends or part-time rates) can be misclassified, and the `5×`-median outlier filter requires `n >= 8` disclosed salaries to trigger.
* **Compensation self-selection bias & no FX conversion:** Adzuna's predicted estimates (`salary_is_predicted`) are intentionally excluded as undisclosed. In markets with low disclosure (e.g. 5–10% in recent Bangalore runs), reported salary bands carry `Low` confidence and may reflect non-representative employers. Requested alternate currencies are noted as assumptions rather than converted.
* **Demand-side-only hiring outlook:** Postings measure employer demand, not candidate supply or application rates. Consequently, `hiring_outlook.confidence` is permanently capped at `Medium`.
* **Country/region mapping limits & lack of remote filter:** `infer_country` covers all 19 Adzuna countries and common cities/states/regions (avoiding collisions such as `"San Francisco, CA"` → `us` rather than Canada `ca`), but lesser-known cities without a country suffix fall back to `ADZUNA_COUNTRY`. Adzuna's API has no native `remote` filter, so remote-only requests record an assumption instead.
* **In-process checkpointing:** `MemorySaver` stores paused runs in memory; restarting the CLI or Streamlit server clears active thread checkpoints.
* **Evaluation coverage:** All 33 tests in `tests/` (`test_analytics.py`, `test_enhancements.py`, `test_graph.py`, `test_resilience.py`, `test_ui.py`) run deterministically offline using mocked HTTP and `OfflineLLM`. Live runs against Adzuna (`in` and `us`) and `google_genai:gemini-3.5-flash-lite` have been verified end-to-end, but a large multi-country, human-labelled accuracy benchmark has not yet been built.

---

## What's Next

1. **Multi-market evaluation suite:** Build a labelled benchmark across 20+ role/country combinations (e.g. `in`, `us`, `gb`, `de`, `ca`, `au`) to measure title-relevance precision/recall, skill extraction F1, and salary-period accuracy.
2. **LLM-assisted borderline relevance:** Keep token overlap as a fast pre-filter, and send borderline titles (`0.4 <= score < 0.66`) to a lightweight LLM classifier to reduce false negatives/positives.
3. **Persistent checkpointing & user preferences:** Replace `MemorySaver` with `SqliteSaver` (or Postgres) so interrupted sessions survive restarts, and add a LangGraph `Store` for saved recruiter preferences (default country, currency, custom skill aliases).
4. **Explicit salary-period parsing & FX conversion:** Parse period cues (`per hour`, `per month`, `LPA`, `per annum`) from enriched full job descriptions before falling back to magnitude thresholds, and add FX conversion when requested currency differs from the local market.
5. **Multi-source aggregation & remote classification:** Add a second job data source alongside Adzuna and classify `remote` / `hybrid` / `onsite` directly from enriched full descriptions.
