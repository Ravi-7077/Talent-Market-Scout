"""Graph nodes and routers. Nodes return partial state updates; routers return the next node name."""
from __future__ import annotations

import json
import math
from datetime import date

from langgraph.types import Send, interrupt

from . import analytics as A
from . import config
from .brief import assemble, build_display, numbers_grounded, template_draft
from .jobs_api import enrich_postings_from_web, search_jobs
from .llm import structured_call, tool_calling_model
from .prompts import (BRIEF_INSTR, BRIEF_SYSTEM, CLARITY_INSTR, CLARITY_SYSTEM, FETCH_INSTR, FETCH_SYSTEM,
                      PLAN_INSTR, PLAN_SYSTEM, SKILL_INSTR, SKILL_SYSTEM)
from .render import to_markdown
from .schemas import BriefDraft, ClarityCheck, HiringRequest, SearchPlan, SkillBatch
from .state import ScoutState

_VAGUE = {"", "any", "anything", "whatever", "idk", "dont know", "don't know", "not sure", "all"}


# =============================================================== Step 1-2: intake + clarify
def assess(state: ScoutState) -> dict:
    """Parse the request and decide if it is clear enough to search. Re-runs after each clarify round."""
    rounds = state.get("clarify_rounds", 0)
    ctx = {"raw_request": state["raw_request"], "qa": state.get("qa", []), "round": rounds}
    try:
        check = structured_call(ClarityCheck, CLARITY_SYSTEM, CLARITY_INSTR, ctx)
    except Exception as e:  # LLM unavailable: degrade to a heuristic parse instead of crashing
        role, _, loc = state["raw_request"].partition(",")
        return {"request": HiringRequest(role=role.strip(), location=loc.strip()).model_dump(), "is_clear": True,
                "pending_questions": [], "warnings": [f"Request analysis failed ({type(e).__name__}); parsed heuristically"]}
    req = check.request
    if not req.role.strip():
        req.role = state["raw_request"].strip()
    upd = {"request": req.model_dump(), "assumptions": check.assumptions}
    if check.is_clear or not check.questions:
        return {**upd, "is_clear": True, "pending_questions": []}
    if rounds >= config.MAX_CLARIFY_ROUNDS:  # user keeps being vague: stop asking, record the assumption
        return {**upd, "is_clear": True, "pending_questions": [],
                "assumptions": check.assumptions + [f"Still unclear after {rounds} clarification round(s) ({q}); "
                                                    "proceeded with the broadest reasonable interpretation."
                                                    for q in check.questions]}
    return {**upd, "is_clear": False, "pending_questions": check.questions[:3]}


def route_after_assess(state: ScoutState) -> str:
    """Decision #1: request clear? -> plan, else pause and ask."""
    return "plan" if state.get("is_clear") else "clarify"


def clarify(state: ScoutState) -> dict:
    """HUMAN-IN-THE-LOOP pause. interrupt() checkpoints the state and returns control to the caller;
    on Command(resume=...) this node restarts and interrupt() returns the user's answers.
    Nothing with side effects may run before interrupt(), because the node body re-executes on resume."""
    questions = state["pending_questions"]
    answers = interrupt({"type": "clarify", "questions": questions})
    if isinstance(answers, dict):
        answers = [answers.get(q, "") for q in questions]
    elif isinstance(answers, str):
        lines = [x for x in answers.splitlines() if x.strip()]
        answers = lines if len(lines) == len(questions) else [answers] * len(questions)
    answers = list(answers) + [""] * (len(questions) - len(answers))
    qa = [{"question": q, "answer": str(a).strip()} for q, a in zip(questions, answers)]
    return {"qa": qa, "clarify_rounds": state.get("clarify_rounds", 0) + 1}


# =============================================================== Step 3: plan + gather
def plan_search(state: ScoutState) -> dict:
    req = state["request"]
    explicit = (state.get("country") or "").lower().strip()
    warnings, assumptions = [], []
    if explicit and explicit not in config.COUNTRY_CURRENCY:
        warnings.append(f"Requested country '{explicit}' is not supported by Adzuna; inferring from location instead.")
        explicit = ""
    loc_text = req.get("location") or state.get("raw_request", "")
    inferred = config.infer_country(loc_text, default=config.ADZUNA_COUNTRY)
    unambiguous = config.infer_country(req.get("location", ""), default="")
    default_country = explicit or inferred
    ctx = {"request": req, "today": date.today().isoformat(), "supported_countries": sorted(config.COUNTRY_CURRENCY),
           "default_country": default_country, "explicit_country": explicit or None,
           "assumptions": state.get("assumptions", [])}
    try:
        plan = structured_call(SearchPlan, PLAN_SYSTEM, PLAN_INSTR, ctx)
    except Exception as e:
        plan = SearchPlan(title_variants=[req["role"]], location=req["location"], country=default_country)
        warnings.append(f"Search planning failed ({type(e).__name__}); defaulted to the literal request in country '{default_country}'")
    plan.country = plan.country.lower().strip()
    if explicit:
        if plan.country != explicit:
            assumptions.append(f"Used selected country '{explicit}' ({config.COUNTRY_NAMES.get(explicit, explicit.upper())}).")
        plan.country = explicit
    elif plan.country not in config.COUNTRY_CURRENCY:
        warnings.append(f"Country '{plan.country}' is not supported by the jobs API; defaulted to '{inferred}'")
        plan.country = inferred
    elif unambiguous and unambiguous != plan.country:
        assumptions.append(f"Matched location '{req.get('location')}' to Adzuna country '{unambiguous}' "
                           f"({config.COUNTRY_NAMES.get(unambiguous, unambiguous.upper())}) instead of '{plan.country}'.")
        plan.country = unambiguous
    if not plan.location.strip() and req.get("location"):
        plan.location = req["location"]
    seen: set[str] = set()
    plan.title_variants = [t for t in [req["role"], *plan.title_variants] if t and not (t.lower() in seen or seen.add(t.lower()))][:4]
    plan.currency = config.COUNTRY_CURRENCY[plan.country]
    if req.get("currency") and req["currency"].upper() != plan.currency:
        assumptions.append(f"Requested currency {req['currency'].upper()} differs from the market's {plan.currency}; "
                           "pay is reported in the local currency (no FX conversion).")
    if (req.get("work_mode") or "").lower() == "remote":
        assumptions.append("The jobs API has no remote filter; results are not restricted to remote roles.")
    return {"plan": plan.model_dump(), "retries": 0, "assumptions": assumptions, "warnings": warnings}


def route_after_plan(state: ScoutState) -> str:
    return "approve_plan" if state.get("require_plan_approval") else "fetch"


_EDITABLE = {"title_variants", "location", "country", "max_days_old", "target_postings", "broader_location"}


def approve_plan(state: ScoutState) -> dict:
    """Optional SECOND pause: user approves or edits the plan before any API call is made."""
    reply = interrupt({"type": "approve_plan", "plan": state["plan"]})
    if not isinstance(reply, dict) or reply.get("approved") is True and len(reply) == 1:
        return {}
    edits = {k: v for k, v in reply.items() if k in _EDITABLE}
    if not edits:
        return {}
    try:
        plan = SearchPlan.model_validate({**state["plan"], **edits})
        plan.currency = config.COUNTRY_CURRENCY.get(plan.country.lower(), plan.currency)
        return {"plan": plan.model_dump(), "assumptions": [f"User edited the search plan: {', '.join(sorted(edits))}."]}
    except Exception as e:
        return {"warnings": [f"Plan edits ignored (invalid: {type(e).__name__})"]}


def _default_calls(plan: SearchPlan) -> list[dict]:
    pages = max(1, min(6, math.ceil(plan.target_postings / config.PAGE_SIZE / len(plan.title_variants))))
    return [{"name": "search_jobs", "id": f"fallback_{i}", "type": "tool_call",
             "args": {"what": t, "where": plan.location, "country": plan.country,
                      "max_days_old": plan.max_days_old, "max_pages": pages}}
            for i, t in enumerate(plan.title_variants)]


def fetch(state: ScoutState) -> dict:
    """The model decides the tool calls; code enforces guardrails (country, date window, page cap, call cap)
    and falls back to plan-derived calls if the model emits none. Postings merge with earlier rounds."""
    plan = SearchPlan.model_validate(state["plan"])
    errors: list[str] = []
    calls: list[dict] = []
    try:
        ai = tool_calling_model([search_jobs]).invoke([
            ("system", FETCH_SYSTEM),
            ("human", f"{FETCH_INSTR}\n\n<context>\n{json.dumps({'plan': plan.model_dump()})}\n</context>")])
        calls = [c for c in (ai.tool_calls or []) if c.get("name") == "search_jobs"]
    except Exception as e:
        errors.append(f"Tool-call planning failed ({type(e).__name__}); used the plan directly")
    if not calls:
        calls = _default_calls(plan)
    new: list[dict] = []
    for call in calls[:config.MAX_TOOL_CALLS]:
        args = dict(call.get("args", {}))
        args.update(country=plan.country, max_days_old=plan.max_days_old)
        args.setdefault("what", plan.title_variants[0])
        args.setdefault("where", plan.location)
        args["max_pages"] = max(1, min(int(args.get("max_pages", 2) or 2), 6))
        try:
            msg = search_jobs.invoke({"name": "search_jobs", "args": args, "id": call.get("id", "x"), "type": "tool_call"})
            if str(msg.content).startswith("ERROR"):
                errors.append(f"'{args['what']}': {msg.content}")
            new += msg.artifact or []
        except Exception as e:  # defensive: a tool bug must not kill the run
            errors.append(f"'{args['what']}': tool crashed ({type(e).__name__})")
    merged = A.dedupe(list(state.get("postings", [])) + new)
    relevant = [p for p in merged if A.relevance_score(p["title"], plan.title_variants) >= config.RELEVANCE_MIN]
    return {"postings": merged, "raw_fetched": state.get("raw_fetched", 0) + len(new),
            "relevant_count": len(relevant), "api_errors": errors}


def route_enough(state: ScoutState) -> str:
    """Decision #2: enough relevant postings? Otherwise broaden (max 2 times), then go on with what we have."""
    if state.get("relevant_count", 0) >= config.MIN_RELEVANT or state.get("retries", 0) >= config.MAX_RETRIES:
        return "prepare_analysis"
    return "broaden"


def broaden(state: ScoutState) -> dict:
    """Retry 1: add adjacent titles, widen the date window. Retry 2: also widen the location."""
    plan = SearchPlan.model_validate(state["plan"])
    n = state.get("retries", 0) + 1
    got = state.get("relevant_count", 0)
    seen = {t.lower() for t in plan.title_variants}
    plan.title_variants = (plan.title_variants + [t for t in plan.broader_title_variants if t.lower() not in seen])[:4]
    plan.max_days_old = max(plan.max_days_old, 60 if n == 1 else 90)
    note = f"Only {got} relevant postings (< {config.MIN_RELEVANT}); broadening #{n}: adjacent titles, last {plan.max_days_old} days"
    if n >= 2 and plan.broader_location and plan.broader_location.lower() != plan.location.lower():
        note += f", location widened from {plan.location} to {plan.broader_location}"
        plan.location, plan.widened = plan.broader_location, True
    return {"plan": plan.model_dump(), "retries": n, "assumptions": [note + "."]}


# =============================================================== Step 4: analysis (map-reduce)
def prepare_analysis(state: ScoutState) -> dict:
    plan, req = SearchPlan.model_validate(state["plan"]), state["request"]
    rel = [p for p in state.get("postings", []) if A.relevance_score(p["title"], plan.title_variants) >= config.RELEVANCE_MIN]
    out: dict = {"assumptions": [], "warnings": []}
    if req.get("seniority"):
        match = [p for p in rel if A.seniority_matches(p["title"], req["seniority"])]
        if len(match) < len(rel):
            if len(match) >= config.MIN_RELEVANT:
                rel = match
                out["assumptions"].append(f"Filtered to '{req['seniority']}' titles ({len(match)} postings).")
            else:
                out["warnings"].append(f"Seniority '{req['seniority']}' filter not applied: only {len(match)} matching titles.")
    rel.sort(key=lambda p: p.get("created") or "", reverse=True)
    if len(rel) > config.MAX_ANALYSE:
        out["warnings"].append(f"{len(rel)} relevant postings; analysed the {config.MAX_ANALYSE} most recent.")
        rel = rel[:config.MAX_ANALYSE]
    if rel and config.JOBS_PROVIDER != "mock" and not config.OFFLINE and state.get("fetch_full_descriptions", config.FETCH_FULL_DESCRIPTIONS):
        rel, enriched = enrich_postings_from_web(rel)
        if enriched:
            out["assumptions"].append(f"Fetched full job descriptions directly from posting websites for {enriched} of {len(rel)} postings.")
    out["relevant"] = rel
    return out


def fan_out(state: ScoutState):
    """Conditional edge returning Send objects: one parallel extract_skills task per batch of postings."""
    rel = state.get("relevant", [])
    if not rel:
        return "aggregate"
    size = config.BATCH_SIZE
    batches = [rel[i:i + size] for i in range(0, len(rel), size)]
    return [Send("extract_skills", {"batch": b, "batch_no": i, "n_batches": len(batches)}) for i, b in enumerate(batches)]


def extract_skills(payload: dict) -> dict:
    """Map step (runs in parallel per batch). LLM extraction; dictionary fallback per posting if it fails."""
    batch = [p for p in payload["batch"] if len(p.get("description", "")) >= 40]
    if not batch:
        return {"skill_rows": []}
    items = [{"id": p["id"], "title": p["title"], "description": p["description"][:3500]} for p in batch]
    got: dict[str, list[str]] = {}
    warnings: list[str] = []
    try:
        res = structured_call(SkillBatch, SKILL_SYSTEM, SKILL_INSTR, {"postings": items})
        ids = {p["id"] for p in batch}
        got = {i.job_id: i.skills for i in res.items if i.job_id in ids}
    except Exception as e:
        warnings.append(f"Skill extraction batch {payload['batch_no'] + 1}/{payload['n_batches']} failed "
                        f"({type(e).__name__}); used dictionary fallback")
    rows, fb = [], 0
    for p in batch:
        if p["id"] in got:
            rows.append({"job_id": p["id"], "skills": got[p["id"]], "source": "llm"})
        else:
            rows.append({"job_id": p["id"], "skills": A.lexicon_skills(p["description"]), "source": "lexicon"})
            fb += 1
    if fb and not warnings:
        warnings.append(f"Batch {payload['batch_no'] + 1}: {fb} postings missing from model output; dictionary fallback used")
    return {"skill_rows": rows, "warnings": warnings}


def aggregate(state: ScoutState) -> dict:
    """Reduce step: merge batch results and compute every statistic deterministically."""
    plan = state["plan"]
    rel, rows = state.get("relevant", []), state.get("skill_rows", [])
    ms = A.market_stats(rel, plan["currency"])
    skills = A.count_skills(rows, len(rel))
    lens = sorted(len(p.get("description", "")) for p in rel)
    stats = {**ms, "skills": skills, "n_skill_analysed": len({r["job_id"] for r in rows}),
             "desc_truncated": bool(lens) and A.percentile(lens, 0.5) <= 550,
             "skill_sources": {s: sum(1 for r in rows if r["source"] == s) for s in ("llm", "lexicon")},
             "search": {"raw_fetched": state.get("raw_fetched", 0), "unique": len(state.get("postings", [])),
                        "retries": state.get("retries", 0), "location": plan["location"],
                        "country": plan["country"], "days": plan["max_days_old"],
                        "n_full_descriptions": sum(1 for p in rel if p.get("description_source") == "website")}}
    stats["display"] = build_display(stats, plan)
    return {"stats": stats}


# =============================================================== Step 5: brief
def _insufficient(state: ScoutState) -> dict:
    n_err = len(state.get("api_errors", []))
    plan, req = state["plan"], state["request"]
    from .schemas import Brief, HiringOutlook, Insight, QA, Recommendations, RunNotes
    why = "the jobs API returned errors" if n_err else "no relevant postings were found"
    brief = Brief(
        role=req["role"], location=req["location"], summary=f"No market brief could be produced: {why} for "
        f"'{req['role']}' in '{plan['location']}'. Try a broader role or location, or retry later.",
        insights=[Insight(dimension="scope", finding=f"0 relevant postings after {state.get('retries', 0)} broadening attempt(s).",
                          confidence="High", confidence_reason="factual statement about this run", n_postings=0)],
        recommendations=Recommendations(job_title=req["role"], salary_band=None, lead_skills=[]),
        hiring_outlook=HiringOutlook(rating="Competitive", confidence="Low",
                                     reason="No evidence available; neutral placeholder, do not rely on it."),
        run_notes=RunNotes(questions_asked=[QA(**q) for q in state.get("qa", [])], postings_fetched=state.get("raw_fetched", 0),
                           postings_relevant=0, postings_analysed=0, search_retries=state.get("retries", 0),
                           assumptions=list(dict.fromkeys(state.get("assumptions", []))),
                           warnings=list(dict.fromkeys(state.get("warnings", []) + state.get("api_errors", [])))))
    return {"brief": brief.model_dump(), "brief_markdown": to_markdown(brief)}


def write_brief(state: ScoutState) -> dict:
    """The LLM writes narrative only; numbers, insights and confidence come from code. The narrative is
    checked for ungrounded figures; one retry with feedback, then a deterministic template."""
    stats = state["stats"]
    if stats["demand"]["n_relevant"] == 0:
        return _insufficient(state)
    llm_stats = {**stats, "skills": [{k: v for k, v in s.items() if k != "evidence_job_ids"} for s in stats["skills"][:12]]}
    ctx = {"request": state["request"], "stats": llm_stats, "assumptions": state.get("assumptions", [])}
    allowed = {s["skill"] for s in stats["skills"]}
    warnings: list[str] = []
    draft = None
    feedback = ""
    for attempt in range(2):
        try:
            d = structured_call(BriefDraft, BRIEF_SYSTEM, BRIEF_INSTR + feedback, ctx).model_dump()
        except Exception as e:
            warnings.append(f"Brief writing failed ({type(e).__name__}); used a template narrative")
            break
        d["lead_skills"] = [s for s in d["lead_skills"] if s in allowed] or [s["skill"] for s in stats["skills"][:5]]
        ok, bad = numbers_grounded(d["summary"] + " " + d["outlook_reason"], stats)
        if ok:
            draft = d
            break
        feedback = f"\n\nYour previous draft used figures not in the stats: {bad}. Use only figures from stats.display."
    if draft is None:
        draft = template_draft(stats, state["request"]["role"])
        if not warnings:
            warnings.append("Narrative contained ungrounded figures twice; replaced with a template narrative")
    brief = assemble(state, stats, draft, warnings)
    return {"brief": brief.model_dump(), "brief_markdown": to_markdown(brief)}
