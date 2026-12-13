"""End-to-end graph tests using the offline LLM and synthetic postings (no network, no keys)."""
import pytest
from langgraph.types import Command

from scout import config, jobs_api, llm
from scout.graph import build_graph
from scout.offline import OfflineLLM
from scout.runner import run
from scout.schemas import Brief


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(config, "OFFLINE", True)
    monkeypatch.setattr(config, "JOBS_PROVIDER", "mock")
    llm.set_llm(None)
    monkeypatch.setattr(jobs_api, "_sleep", lambda s: None)
    yield
    llm.set_llm(None)


def never(payload):
    raise AssertionError(f"unexpected pause: {payload}")


def test_clear_request_skips_pause():
    res = run("Data Analyst, Bangalore", never)
    b = Brief.model_validate(res["brief"])
    assert b.run_notes.questions_asked == []
    assert b.hiring_outlook.rating in {"Favourable", "Competitive", "Hard to fill"}
    assert b.recommendations.salary_band and b.recommendations.salary_band.low < b.recommendations.salary_band.high
    assert all(i.confidence in {"High", "Medium", "Low"} and i.n_postings >= 0 for i in b.insights)
    assert "## Insights" in res["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes_on_same_thread():
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t1"}}
    r1 = g.invoke({"raw_request": "Engineer, Texas"}, cfg)
    q = r1["__interrupt__"][0].value
    assert q["type"] == "clarify" and 1 <= len(q["questions"]) <= 3
    assert g.get_state(cfg).next == ("clarify",)               # truly paused, state checkpointed
    r2 = g.invoke(Command(resume=["Data engineer", "Austin"]), cfg)
    b = Brief.model_validate(r2["brief"])
    assert [x.answer for x in b.run_notes.questions_asked] == ["Data engineer", "Austin"]
    assert b.role == "Data engineer" and "Austin" in b.location


def test_vague_answers_do_not_loop_forever():
    asked = []
    def vague(payload):
        asked.append(payload)
        return ["idk"] * len(payload["questions"])
    res = run("Engineer, Texas", vague)
    assert len(asked) <= config.MAX_CLARIFY_ROUNDS
    b = Brief.model_validate(res["brief"])
    assert any("Still unclear" in a for a in b.run_notes.assumptions)


def test_plan_approval_second_pause_with_edit():
    seen = []
    def ask(p):
        seen.append(p["type"])
        return {"max_days_old": 14}
    res = run("Data Analyst, Bangalore", ask, approve_plan=True)
    assert seen == ["approve_plan"]
    assert res["plan"]["max_days_old"] == 14
    assert any("edited the search plan" in a for a in res["brief"]["run_notes"]["assumptions"])


def test_broadens_at_most_twice_then_continues_and_says_so(monkeypatch):
    res = run("Data Analyst, Smalltown", never)
    b = Brief.model_validate(res["brief"])
    assert b.run_notes.search_retries == 2
    assert any("broadening #1" in a for a in b.run_notes.assumptions)
    assert any(i.dimension == "scope" for i in b.insights)
    assert all(i.confidence != "High" or i.dimension == "scope" for i in b.insights)   # capped after broadening


def test_total_api_failure_degrades_gracefully(monkeypatch):
    def boom(*a, **k):
        raise jobs_api.JobsAPIError("Adzuna unavailable after retries (HTTP 503)")
    monkeypatch.setattr(config, "JOBS_PROVIDER", "adzuna")
    monkeypatch.setattr(jobs_api, "fetch_adzuna", boom)
    res = run("Data Analyst, Bangalore", never)
    b = Brief.model_validate(res["brief"])
    assert b.run_notes.postings_relevant == 0 and b.hiring_outlook.confidence == "Low"
    assert any("unavailable" in w for w in b.run_notes.warnings)


def test_large_volume_is_batched_and_merged(monkeypatch):
    monkeypatch.setattr(config, "BATCH_SIZE", 10)
    calls = []
    orig = OfflineLLM._SkillBatch
    def spy(self, schema, c):
        calls.append(len(c["postings"])); return orig(self, schema, c)
    monkeypatch.setattr(OfflineLLM, "_SkillBatch", spy)
    res = run("Data Analyst, Bangalore", never)
    assert len(calls) > 3 and max(calls) <= 10
    assert res["brief"]["run_notes"]["postings_analysed"] == sum(calls)


def test_llm_skill_extraction_failure_falls_back_to_dictionary(monkeypatch):
    def bad(self, schema, c):
        raise ValueError("malformed output")
    monkeypatch.setattr(OfflineLLM, "_SkillBatch", bad)
    res = run("Data Analyst, Bangalore", never)
    b = Brief.model_validate(res["brief"])
    assert b.recommendations.lead_skills and any("fallback" in w for w in b.run_notes.warnings)


def test_ungrounded_numbers_in_narrative_are_rejected(monkeypatch):
    def lying(self, schema, c):
        return schema(summary="There are 98765 openings and pay is 424242 a year.", recommended_title="X",
                      lead_skills=["Python"], outlook="Competitive", outlook_reason="Because 31337.")
    monkeypatch.setattr(OfflineLLM, "_BriefDraft", lying)
    res = run("Data Analyst, Bangalore", never)
    assert "98765" not in res["brief_markdown"]
    assert any("ungrounded" in w for w in res["brief"]["run_notes"]["warnings"])
