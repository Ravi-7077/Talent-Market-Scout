"""Interactive web UI:  streamlit run app.py   (handles both human-in-the-loop pauses)."""
import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout import analytics as A
from scout import config
from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
st.title("🔎 Talent Market Scout")
st.caption("Evidence-backed hiring market intelligence from live Adzuna postings & direct website descriptions.")

ss = st.session_state
if "graph" not in ss:   # one graph + MemorySaver per browser session; thread_id ties pauses to resumes
    ss.graph, ss.cfg, ss.result = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 60}, None


def advance(inp):
    with st.spinner("Scouting live job market data..."):
        ss.result = ss.graph.invoke(inp, ss.cfg)


if ss.result is None:
    req = st.text_input("Hiring request", placeholder="Data Analyst, Bangalore")
    country_options = ["auto"] + sorted(
        config.COUNTRY_CURRENCY,
        key=lambda c: config.COUNTRY_NAMES.get(c, c),
    )

    def _fmt_country(code: str) -> str:
        if code == "auto":
            return f"Auto-detect from location (fallback: {config.COUNTRY_NAMES.get(config.ADZUNA_COUNTRY, config.ADZUNA_COUNTRY.upper())} [{config.ADZUNA_COUNTRY}])"
        return f"{config.COUNTRY_NAMES.get(code, code.upper())} ({code}) — {config.COUNTRY_CURRENCY[code]}"

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_country = st.selectbox("Adzuna Country / Market", options=country_options, format_func=_fmt_country)
    with col2:
        st.caption(f"Provider: `{config.JOBS_PROVIDER}` · Model: `{config.MODEL}`")

    fetch_full = st.checkbox("Fetch full job descriptions directly from posting websites", value=config.FETCH_FULL_DESCRIPTIONS)
    approve = st.checkbox("Let me approve the search plan before fetching")

    if st.button("Run", disabled=not req):
        payload: dict = {
            "raw_request": req,
            "require_plan_approval": approve,
            "fetch_full_descriptions": fetch_full,
        }
        if selected_country != "auto":
            payload["country"] = selected_country
        advance(payload)
        st.rerun()
elif ss.result.get("__interrupt__"):
    p = ss.result["__interrupt__"][0].value
    if p["type"] == "clarify":
        st.info("I need a little more information to search the right market.")
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(p["questions"])]
            if st.form_submit_button("Continue"):
                advance(Command(resume=answers))
                st.rerun()
    else:
        st.info("Review the search plan. Edit the JSON if you want to change it.")
        with st.form("plan"):
            txt = st.text_area("Plan", json.dumps(p["plan"], indent=2), height=300)
            if st.form_submit_button("Approve and fetch"):
                try:
                    advance(Command(resume=json.loads(txt)))
                    st.rerun()
                except json.JSONDecodeError:
                    st.error("That is not valid JSON.")
else:
    brief = ss.result["brief"]
    stats = brief.get("metrics") or {}
    demand = stats.get("demand") or {}
    comp = stats.get("compensation") or {}
    search_info = stats.get("search") or {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Relevant Postings", demand.get("n_relevant", 0), f"{search_info.get('raw_fetched', 0)} fetched")
    if "median" in comp:
        c2.metric("Median Annual Pay", A.fmt_money(comp["median"], comp["currency"]))
        c3.metric("Pay Disclosure", f"{round(comp.get('disclosure_share', 0) * 100)}%", f"{comp.get('n_used', 0)} postings")
    else:
        c2.metric("Median Annual Pay", "N/A")
        c3.metric("Pay Disclosure", "0%")
    c4.metric(
        "Website Full Descriptions",
        search_info.get("n_full_descriptions", 0),
        f"Market: {search_info.get('country', '').upper() or 'N/A'}",
    )

    st.markdown(ss.result["brief_markdown"], unsafe_allow_html=True)

    skills = stats.get("skills") or []
    employers = demand.get("top_employers") or []
    relevant = ss.result.get("relevant") or []

    if skills or employers or relevant:
        tab_skills, tab_emp, tab_posts = st.tabs(["Skills Breakdown", "Top Employers", "Sample Live Postings"])
        with tab_skills:
            if skills:
                st.dataframe(
                    [{"Skill": s["skill"], "Postings": s["postings"], "Share %": round(s["share"] * 100, 1)} for s in skills],
                    use_container_width=True,
                )
            else:
                st.caption("No skills extracted.")
        with tab_emp:
            if employers:
                st.dataframe(
                    [{"Employer": e["employer"], "Postings": e["postings"]} for e in employers],
                    use_container_width=True,
                )
            else:
                st.caption("No employer data.")
        with tab_posts:
            if relevant:
                rows = []
                for p in relevant[:30]:
                    pay = A.posting_annual_pay(p, comp.get("currency", p.get("currency", "")))
                    rows.append({
                        "Title": p.get("title", ""),
                        "Company": p.get("company", ""),
                        "Location": p.get("location", ""),
                        "Annual Pay": A.fmt_money(pay["mid"], p.get("currency", "")) if pay else "Undisclosed",
                        "Source": p.get("description_source", "api_snippet"),
                        "URL": p.get("url") or "",
                    })
                st.dataframe(
                    rows,
                    use_container_width=True,
                    column_config={"URL": st.column_config.LinkColumn("Posting Link")},
                )
            else:
                st.caption("No postings available.")

    dl1, dl2, dl3 = st.columns([1, 1, 2])
    with dl1:
        st.download_button("Download brief.json", json.dumps(brief, indent=2), "brief.json")
    with dl2:
        st.download_button("Download brief.md", ss.result["brief_markdown"], "brief.md")
    with dl3:
        if st.button("New request"):
            del ss["graph"]
            st.rerun()
