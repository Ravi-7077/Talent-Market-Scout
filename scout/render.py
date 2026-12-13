"""Brief -> readable Markdown."""
from .schemas import Brief


def to_markdown(b: Brief) -> str:
    L = [f"# Talent Market Brief: {b.role}, {b.location}", "", "## Summary", b.summary, "",
         f"## Hiring outlook: **{b.hiring_outlook.rating}** ({b.hiring_outlook.confidence} confidence)",
         b.hiring_outlook.reason, "", "## Insights", "",
         "| # | Dimension | Finding | Confidence | Postings |", "|---|---|---|---|---|"]
    for i, x in enumerate(b.insights, 1):
        L.append(f"| {i} | {x.dimension} | {x.finding.replace('|', '/')} | {x.confidence} | {x.n_postings} |")
    L += ["", "<details><summary>Confidence reasoning and evidence IDs</summary>", ""]
    for i, x in enumerate(b.insights, 1):
        L.append(f"- **{i}** {x.confidence}: {x.confidence_reason}. Evidence: {', '.join(x.evidence_job_ids) or 'n/a'}")
    L += ["", "</details>", "", "## Recommendations", f"- **Job title:** {b.recommendations.job_title}"]
    sb = b.recommendations.salary_band
    L.append(f"- **Salary band:** {sb.currency} {sb.low:,} to {sb.high:,} per year (median {sb.median:,}); {sb.basis}"
             if sb else "- **Salary band:** not available (no disclosed pay in the postings)")
    L += [f"- **Lead the job description with:** {', '.join(b.recommendations.lead_skills)}", "", "## Run notes"]
    n = b.run_notes
    L.append("- **Questions asked:** " + ("; ".join(f"“{q.question}” → “{q.answer}”" for q in n.questions_asked) or "none (request was clear)"))
    L.append(f"- **Postings:** {n.postings_fetched} fetched, {n.postings_relevant} relevant, {n.postings_analysed} analysed for skills; "
             f"{n.search_retries} search broadening(s)")
    L += [f"- **Assumption:** {a}" for a in n.assumptions] + [f"- **Warning:** {w}" for w in n.warnings]
    return "\n".join(L) + "\n"
