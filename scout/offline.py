"""Deterministic stand-in for an LLM (SCOUT_OFFLINE=1 and tests). It follows the same interface the
nodes use (with_structured_output / bind_tools) so the whole graph runs without API keys.
It is heuristic and intentionally simple -- it is NOT a substitute for a real model's quality."""
import json
import re

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from . import analytics, config

_GENERIC = {"engineer", "developer", "manager", "analyst", "consultant", "specialist", "designer", "executive"}
_REGIONS = {"texas", "california", "florida", "karnataka", "maharashtra", "india", "usa", "uk"}
_BROADER = {"bangalore": "Karnataka", "bengaluru": "Karnataka", "dallas": "Texas", "austin": "Texas",
            "houston": "Texas", "smalltown": "smallregion"}
_VAGUE = {"", "any", "anything", "whatever", "idk", "dont know", "don't know", "not sure", "all"}


def _ctx(messages) -> dict:
    text = messages[-1][1] if isinstance(messages[-1], tuple) else messages[-1].content
    m = re.search(r"<context>\n(.*)\n</context>", text, re.S)
    return json.loads(m.group(1)) if m else {}


def _parse(raw: str) -> tuple[str, str]:
    parts = [p.strip() for p in re.split(r",| in ", raw or "", maxsplit=1)]
    return parts[0], (parts[1] if len(parts) > 1 else "")


class OfflineLLM:
    def with_structured_output(self, schema):
        return RunnableLambda(lambda msgs: getattr(self, "_" + schema.__name__)(schema, _ctx(msgs)))

    def bind_tools(self, tools):
        def call(msgs):
            plan = _ctx(msgs)["plan"]
            pages = max(1, min(6, -(-plan["target_postings"] // 50 // max(len(plan["title_variants"]), 1))))
            calls = [{"name": "search_jobs", "id": f"call_{i}", "type": "tool_call",
                      "args": {"what": t, "where": plan["location"], "country": plan["country"],
                               "max_days_old": plan["max_days_old"], "max_pages": pages}}
                     for i, t in enumerate(plan["title_variants"])]
            return AIMessage(content="", tool_calls=calls)
        return RunnableLambda(call)

    # --- structured outputs
    def _ClarityCheck(self, schema, c):
        role, loc = _parse(c["raw_request"])
        questions: list[str] = []
        for qa in c.get("qa", []):
            ans = qa["answer"].strip()
            if qa["question"].startswith("Which kind"):
                if ans.lower() not in _VAGUE:
                    role = ans
            elif qa["question"].startswith("Do you mean"):
                if ans.lower() not in _VAGUE and not re.search(r"whole|entire|state|anywhere", ans.lower()):
                    loc = ans
        if not role or role.lower() in _GENERIC:
            questions.append(f"Which kind of {role or 'role'} do you mean (e.g. software, data, civil, mechanical)?")
        if loc.lower() in _REGIONS and not any(q["question"].startswith("Do you mean") for q in c.get("qa", [])):
            questions.append(f"Do you mean all of {loc}, or one city/metro within it?")
        return schema(request={"role": role, "location": loc}, is_clear=not questions, questions=questions[:3])

    def _SearchPlan(self, schema, c):
        r = c["request"]
        loc = r["location"]
        country = c.get("explicit_country") or config.infer_country(loc, default=c.get("default_country") or config.ADZUNA_COUNTRY)
        return schema(title_variants=[r["role"]], broader_title_variants=[f"{r['role']} Consultant"],
                      location=loc.title(), broader_location=_BROADER.get(loc.lower(), ""), country=country,
                      max_days_old=30, target_postings=200,
                      currency=config.COUNTRY_CURRENCY.get(country, "USD"))

    def _SkillBatch(self, schema, c):
        return schema(items=[{"job_id": p["id"], "skills": analytics.lexicon_skills(p["description"])}
                             for p in c["postings"]])

    def _BriefDraft(self, schema, c):
        from .brief import template_draft
        return schema(**template_draft(c["stats"], c["request"]["role"]))
