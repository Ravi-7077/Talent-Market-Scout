# Talent Market Scout

A human-in-the-loop **LangGraph** agent that turns a hiring request ("Data Analyst, Bangalore") into an
evidence-backed talent market brief: demand, pay, in-demand skills, a recommended job title/salary band, and a
hiring outlook. Output is Pydantic-validated JSON plus readable Markdown.

## The key design idea: the LLM never does the arithmetic

| Done by **code** (deterministic, testable) | Done by the **LLM** |
|---|---|
| dedupe, relevance filtering, salary annualisation, medians/quartiles, disclosure share, employer counts, recency, skill counting + spelling-variant merge, **confidence tags**, salary band | request triage and clarifying questions, search planning, **tool calling**, skill *extraction* from text, brief *narrative* (summary, title, outlook + reason) |

Every number in the brief comes from `scout/analytics.py` and carries the posting IDs behind it. The LLM's
narrative is then **checked**: any multi-digit figure not present in the computed stats is rejected (one retry with
feedback, then a template narrative). This is what makes "every number traces back to real postings" enforceable
rather than hoped-for.

## Architecture

```
START → assess ─clear→ plan ─(approval on?)→ approve_plan ┐
          ↑  └unclear→ clarify (interrupt) ┐              ↓
          └───────────────────────────────┘             fetch ─enough, or 2 retries used→ prepare_analysis
                                                           ↑ └too few→ broaden ┘                 │ Send × N batches
                          write_brief → END ← aggregate ←──────── extract_skills (parallel) ←────┘
```
Full diagram: [`docs/graph.mmd`](docs/graph.mmd) (generated from the compiled graph).

**State** (`scout/state.py`, a `TypedDict`): `raw_request`, `request`, `is_clear`, `pending_questions`, `qa` (reducer: append),
`clarify_rounds`, `assumptions`/`warnings`/`api_errors` (reducers: append), `plan`, `retries`, `postings`, `raw_fetched`,
`relevant_count`, `relevant`, `skill_rows` (reducer: merges parallel batches), `stats`, `brief`, `brief_markdown`.

| Requirement | Where |
|---|---|
| StateGraph + typed state | `scout/graph.py`, `scout/state.py` |
| `interrupt()` + `Command(resume=…)` + checkpointer | `nodes.clarify`, `nodes.approve_plan`, `runner.run`, `MemorySaver` in `graph.py` |
| Conditional edges (clarify/skip, enough/broaden) | `route_after_assess`, `route_enough` |
| `@tool` bound to the model | `jobs_api.search_jobs`, bound in `nodes.fetch` |
| Structured output via Pydantic | `schemas.py`, `llm.structured_call` |
| **Extras** | 2nd pause (plan approval), `Send` parallel batches, retries + fallback model, Streamlit UI |

### Decisions worth knowing
* **Clarify is a loop, with a guard.** After the user answers, `assess` re-runs with the Q&A. After 2 rounds it stops asking and records an assumption, so a vague answer can't trap the run.
* **Model decides tool calls; code enforces guardrails** (country, date window, page cap, ≤6 calls) and falls back to plan-derived calls if the model emits none. The tool returns a short summary to the model and the postings as a `content_and_artifact`, so 300 postings never enter the model's context.
* **Predicted salaries are treated as undisclosed.** Adzuna flags its own estimates (`salary_is_predicted`); counting them would present a guess as employer evidence.
* **Batching always, not only >200.** Postings are split into batches of 40 and fanned out in parallel via `Send`; results merge through a reducer. It satisfies "split if >200" and keeps latency flat.
* **Broadening is staged:** retry 1 adds adjacent titles + 60-day window; retry 2 also widens the location. Widened/broadened evidence is capped at *Medium* confidence and called out in an insight.
* **Country & region handling:** `plan_search` and `fetch_adzuna` infer the 2-letter Adzuna country from the requested city/region/country (e.g. Bangalore → `in`, London → `gb`, Texas → `us`, Munich → `de`), honour explicit `--country` / UI selection, and fall back to `ADZUNA_COUNTRY` from `.env` rather than hardcoding `us`. Country-only queries (e.g. "India") search the whole market cleanly.
* **Direct website enrichment:** Because Adzuna API snippets are truncated (~500 chars), `prepare_analysis` fetches full job descriptions directly from the posting URLs (`JSON-LD JobPosting` / page body, up to `SCOUT_MAX_ENRICH`, toggleable via `SCOUT_FETCH_FULL_DESC` or `--no-web-enrich`) whenever live fetching is enabled.
* **Seniority** in the request filters titles only when ≥ `MIN_RELEVANT` postings match; otherwise the filter is skipped and a warning is recorded.

### Confidence tags (thresholds are mine; defined in `config.py`)
* **High**: ≥ 30 postings. **Medium**: 10–29. **Low**: < 10. Rationale: with fewer than ~10 postings one employer can dominate; ~30 is where medians/shares stabilise for a single-market snapshot.
* Downgrade one level if pay spread is wide (IQR/median > 0.6): the evidence is "mixed".
* Cap at *Medium* when the search was broadened/widened, when < 25% of postings disclose pay, when descriptions are truncated snippets (skills), and always for the hiring outlook (we hold demand-side data only, no candidate supply).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # add ADZUNA_APP_ID/KEY and one LLM key; set SCOUT_MODEL
```
Free Adzuna key: <https://developer.adzuna.com/>. Any provider works via `SCOUT_MODEL="<provider>:<model>"`
(install its `langchain-*` package). Optional `SCOUT_FALLBACK_MODEL` is used if the primary fails.

## Run
```bash
python -m scout.cli "Data Analyst, Bangalore"            # clear → straight through (infers country 'in')
python -m scout.cli "Data Analyst, Bangalore" --country in   # explicit Adzuna market override
python -m scout.cli "Engineer, Texas"                    # ambiguous → pauses and asks
python -m scout.cli "Data Analyst, Bangalore" --approve-plan   # second pause: approve/edit the plan
streamlit run app.py                                     # web UI (country selector, live postings, both pauses)
python scripts/run_samples.py                            # regenerate samples/ with real data
pytest                                                   # 33 tests, fully offline
```
Outputs are saved to `runs/<timestamp>-<request>/{brief.json, brief.md, questions.json}`.

**Offline mode** (`SCOUT_OFFLINE=1 JOBS_PROVIDER=mock`) uses synthetic postings and a deterministic stand-in model so the
whole graph (pauses, loops, batching) runs with no keys. It exists for tests/CI and demos of the *plumbing*; it says
nothing about real-world quality.

## Edge cases handled (and tested)
Ambiguous request → pause/resume on the same thread · vague answers (bounded loop) · too few postings (broaden ≤ 2, then
proceed and say so) · >200 postings (parallel batches) · missing/predicted/hourly/monthly/outlier salaries · API 429/5xx/timeout
(backoff, partial pages kept, auth fail-fast) · total API failure (a clearly labelled "no data" brief, not a crash) ·
malformed LLM output (validation, 3 retries, fallback model, dictionary skill-extraction fallback) · ungrounded numbers in the narrative.

## Known limitations
* **Adzuna descriptions are truncated** (~500 chars), so skill shares are under-counted; capped at Medium and stated in the brief.
* **Salary period is inferred from magnitude** (hourly/monthly/annual thresholds per currency). Edge values can be misclassified; outliers (>5× median) are dropped and counted.
* **No FX conversion**: pay is in the market's local currency; a different requested currency is recorded as an assumption.
* **Relevance is title-token matching** (≥ 2/3 of a variant's core tokens): cheap and explainable, but misses unusual titles and passes some near-misses.
* **Dedupe is heuristic** (id, then title+company+location+description prefix); two truly identical openings merge.
* **Hiring outlook is a demand-side judgment**, never above Medium confidence; there is no candidate-supply data.
* **Remote** can't be filtered via Adzuna; noted as an assumption. `MemorySaver` is in-process, so a restart loses paused runs (use `SqliteSaver` to persist).
* The checked-in `samples/` were generated **offline/synthetically**; regenerate with real keys before submitting.

## Layout
```
scout/  config · schemas · state · graph · nodes · analytics · brief · render · llm · jobs_api · mock_jobs · offline · runner · cli
app.py  Streamlit UI        tests/  analytics, graph, resilience, UI        scripts/run_samples.py        docs/
```
