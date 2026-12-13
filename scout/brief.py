"""Assemble the final Brief. The LLM writes only the narrative (BriefDraft); insights, confidence tags,
salary band and every number are computed here, then the narrative is checked against the numbers."""
from __future__ import annotations

import json
import re

from . import analytics as A
from .schemas import (Brief, BriefDraft, HiringOutlook, Insight, QA, Recommendations, RunNotes, SalaryBand)


def _up(s: str) -> str:
    return s[:1].upper() + s[1:]


def build_display(stats: dict, plan: dict) -> dict:
    d, c = stats["demand"], stats["compensation"]
    s = stats["search"]
    disp = {
        "volume": f"{d['n_relevant']} relevant postings in {plan['location'] or plan['country'].upper()} "
                  f"over the last {plan['max_days_old']} days",
        "recency": (f"median posting age {d['median_age_days']} days, {round((d['share_last_14d'] or 0) * 100)}% "
                    f"posted in the last 14 days") if d["median_age_days"] is not None else "posting dates unavailable",
        "employers": ", ".join(f"{e['employer']} ({e['postings']})" for e in d["top_employers"][:3]),
    }
    if "median" in c:
        cur = c["currency"]
        disp.update(median=A.fmt_money(c["median"], cur), band=f"{A.fmt_money(c['p25'], cur)} to {A.fmt_money(c['p75'], cur)}",
                    disclosure=f"{round(c['disclosure_share'] * 100)}%")
    disp["skills"] = ", ".join(f"{x['skill']} ({round(x['share'] * 100)}%)" for x in stats["skills"][:8])
    return disp


def template_draft(stats: dict, role: str) -> dict:
    """Deterministic narrative used when the LLM output fails validation, and by the offline model."""
    d, disp = stats["demand"], stats["display"]
    n, recent = d["n_relevant"], d.get("share_last_14d") or 0
    outlook = "Hard to fill" if n >= 250 and recent > 0.6 else "Competitive" if n >= 60 else "Favourable"
    skills = [x["skill"] for x in stats["skills"][:5]] or ["Communication"]
    pay = f" Disclosed pay centres on {disp['median']} per year." if "median" in disp else ""
    return {"summary": f"{_up(disp['volume'])}.{pay} The most requested skills are {', '.join(skills[:3])}.",
            "recommended_title": role, "lead_skills": skills, "outlook": outlook,
            "outlook_reason": f"Demand-side signals only: {disp['volume']}; {disp['recency']}."}


def _numeric_tokens(text: str) -> set[str]:
    return {t.replace(",", "").rstrip(".") for t in re.findall(r"\d[\d,]*\.?\d*", text)}


def numbers_grounded(text: str, stats: dict) -> tuple[bool, list[str]]:
    """Every multi-digit figure in LLM-written text must appear in the computed stats."""
    allowed = _numeric_tokens(json.dumps(stats, default=str))

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            yield x
    for v in walk(stats):
        allowed |= {str(round(v)), f"{v:.1f}".rstrip("0").rstrip(".")}
        if 0 <= v <= 1:
            allowed.add(str(round(v * 100)))
    bad = [t for t in _numeric_tokens(text) if (len(t) >= 2 or "." in t) and t not in allowed]
    return not bad, bad


def build_insights(stats: dict, plan: dict, retries: int) -> list[Insight]:
    d, c, sk, disp = stats["demand"], stats["compensation"], stats["skills"], stats["display"]
    scope_cap = "Medium" if (retries > 0 or plan.get("widened")) else None
    scope_why = "the search was broadened, so the evidence comes from a relaxed query"
    out: list[Insight] = []

    def add(dim, finding, n, ids, *, dispersion=None, cap=None, force=None, why_cap=None):
        conf, why = (force, "factual statement about this run") if force else A.confidence(n, dispersion=dispersion, cap=cap, cap_reason=why_cap or scope_why)
        out.append(Insight(dimension=dim, finding=finding, confidence=conf, confidence_reason=why,
                           n_postings=n, evidence_job_ids=ids))

    sc = stats["search"]
    add("demand", f"{_up(disp['volume'])} ({sc['raw_fetched']} fetched, {sc['unique']} after removing duplicates, "
                  f"{d['n_relevant']} matched the title).", d["n_relevant"], d["evidence_job_ids"], cap=scope_cap)
    if d["median_age_days"] is not None:
        add("demand", f"Postings are fresh: {disp['recency']}.", d["n_relevant"], d["evidence_job_ids"], cap=scope_cap)
    if d["top_employers"]:
        add("demand", f"Top hiring employers: {disp['employers']}; the top three account for "
                      f"{round(d['top3_share'] * 100)}% of postings across {d['n_employers']} employers.",
            d["n_relevant"], d["evidence_job_ids"], cap=scope_cap)
    if "median" in c:
        extra = []
        if c["n_converted"]:
            extra.append(f"{c['n_converted']} hourly/monthly figures annualised")
        if c["n_outliers_excluded"]:
            extra.append(f"{c['n_outliers_excluded']} implausible values excluded")
        if c["n_predicted_ignored"]:
            extra.append(f"{c['n_predicted_ignored']} job-board estimates ignored")
        cap = "Medium" if (scope_cap or c["disclosure_share"] < 0.25) else None
        low_disc = c["disclosure_share"] < 0.25 and not scope_cap
        add("compensation", f"Median disclosed pay is {disp['median']} per year (middle 50%: {disp['band']}) across "
                            f"{c['n_used']} postings; {disp['disclosure']} of relevant postings disclose pay"
                            f"{' (' + '; '.join(extra) + ')' if extra else ''}. Employers that omit pay may pay differently.",
            c["n_used"], c["evidence_job_ids"], dispersion=c["dispersion"], cap=cap,
            why_cap="fewer than 25% of postings disclose pay, so the sample may be biased" if low_disc else None)
    else:
        add("compensation", "No relevant posting discloses pay, so no salary range can be reported.", 0, [], force="Low")
    if sk:
        cap = "Medium" if (scope_cap or stats["desc_truncated"]) else None
        trunc = stats["desc_truncated"] and not scope_cap
        n_full = sc.get("n_full_descriptions", 0)
        full_note = f"; {n_full} enriched with full website descriptions" if n_full else ""
        add("skills", f"Most requested skills (share of {stats['n_skill_analysed']} postings, counted once per posting{full_note}): "
                      f"{disp['skills']}.", stats["n_skill_analysed"], sk[0]["evidence_job_ids"], cap=cap,
            why_cap="job-board descriptions are truncated snippets, so skills are under-counted" if trunc else None)
    notes = []
    if retries:
        notes.append(f"the search was broadened {retries} time(s)")
    if plan.get("widened"):
        notes.append(f"the location was widened to {plan['location']}")
    if notes:
        add("scope", "Results come from a relaxed search: " + " and ".join(notes) + ".", d["n_relevant"], [], force="High")
    return out


def assemble(state: dict, stats: dict, draft: dict, extra_warnings: list[str]) -> Brief:
    plan, req = state["plan"], state["request"]
    retries = state.get("retries", 0)
    n = stats["demand"]["n_relevant"]
    c = stats["compensation"]
    band = None
    if "median" in c:
        band = SalaryBand(currency=c["currency"], low=c["p25"], median=c["median"], high=c["p75"],
                          basis=f"middle 50% of {c['n_used']} disclosed salaries, annualised")
    conf, why = A.confidence(n, cap="Medium")  # outlook never exceeds Medium: no supply-side data
    outlook = HiringOutlook(rating=draft["outlook"], reason=draft["outlook_reason"], confidence=conf)
    seen, assumptions = set(), []
    for a in state.get("assumptions", []):
        if a not in seen:
            seen.add(a); assumptions.append(a)
    return Brief(
        role=req["role"], location=req["location"] or plan["country"].upper(), summary=draft["summary"],
        insights=build_insights(stats, plan, retries),
        recommendations=Recommendations(job_title=draft["recommended_title"], salary_band=band,
                                        lead_skills=draft["lead_skills"]),
        hiring_outlook=outlook,
        run_notes=RunNotes(questions_asked=[QA(**q) for q in state.get("qa", [])],
                           postings_fetched=stats["search"]["raw_fetched"], postings_relevant=n,
                           postings_analysed=stats["n_skill_analysed"], search_retries=retries,
                           assumptions=assumptions,
                           warnings=list(dict.fromkeys(list(state.get("warnings", [])) + extra_warnings
                                                       + list(state.get("api_errors", []))))),
        metrics=stats)
