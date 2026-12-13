from datetime import datetime, timezone

from scout import analytics as A


def P(i, title="Data Analyst", company="A", lo=None, hi=None, pred=False, desc="x" * 50, created="2026-12-10T00:00:00Z", loc="Pune"):
    return {"id": str(i), "title": title, "company": company, "location": loc, "salary_min": lo, "salary_max": hi,
            "salary_predicted": pred, "description": desc, "created": created}


def test_relevance_ignores_seniority_and_requires_core_tokens():
    assert A.relevance_score("Senior Data Analyst - BI", ["Data Analyst"]) == 1
    assert A.relevance_score("Data Scientist", ["Data Analyst"]) == 0.5
    assert A.relevance_score("Data Analysts", ["Data Analyst"]) == 1


def test_dedupe_by_id_and_repost_prefers_posting_with_pay():
    d = A.dedupe([P(1), P(1), P(2, lo=100000, hi=120000), P(3)])
    assert len(d) == 1 and d[0]["id"] == "2"


def test_distinct_openings_with_different_text_are_kept():
    assert len(A.dedupe([P(1, desc="role for team alpha " * 5), P(2, desc="role for team beta " * 5)])) == 2


def test_salary_annualisation_hourly_monthly_annual_and_inr():
    assert A.posting_annual_pay(P(1, lo=40, hi=60), "USD")["mid"] == 50 * 2080
    assert A.posting_annual_pay(P(1, lo=4000, hi=6000), "USD")["mid"] == 5000 * 12
    assert A.posting_annual_pay(P(1, lo=80000, hi=100000), "USD")["period"] == "annual"
    assert A.posting_annual_pay(P(1, lo=600000, hi=900000), "INR")["period"] == "annual"
    assert A.posting_annual_pay(P(1, lo=40000, hi=60000), "INR")["period"] == "monthly"


def test_predicted_or_missing_salary_counts_as_undisclosed():
    assert A.posting_annual_pay(P(1, lo=90000, hi=100000, pred=True), "USD") is None
    assert A.posting_annual_pay(P(1), "USD") is None


def test_one_sided_salary_and_percentiles():
    assert A.posting_annual_pay(P(1, lo=90000), "USD")["mid"] == 90000
    assert A.percentile([1, 2, 3, 4, 5], 0.5) == 3 and A.percentile([10, 20], 0.25) == 12.5


def test_market_stats_outlier_exclusion_and_disclosure_share():
    ps = [P(i, lo=100000 + i * 1000, hi=110000 + i * 1000) for i in range(10)]
    ps += [P(99, lo=9000000, hi=9500000)] + [P(100 + i) for i in range(5)]
    s = A.market_stats(ps, "USD", now=datetime(2026, 12, 12, tzinfo=timezone.utc))
    c = s["compensation"]
    assert c["n_disclosed"] == 11 and c["n_outliers_excluded"] == 1 and c["n_used"] == 10
    assert abs(c["disclosure_share"] - 11 / 16) < 0.01 and c["p25"] < c["median"] < c["p75"] < 200000


def test_no_salary_data_does_not_crash():
    s = A.market_stats([P(1), P(2)], "USD")
    assert s["compensation"]["n_disclosed"] == 0 and "median" not in s["compensation"]


def test_skills_merge_variants_and_count_once_per_posting():
    rows = [{"job_id": "1", "skills": ["Postgres", "PostgreSQL", "postgre sql", "Python"]},
            {"job_id": "2", "skills": ["PostgreSQL", "python3"]}, {"job_id": "3", "skills": ["Excel"]}]
    out = {x["skill"]: x for x in A.count_skills(rows, 3)}
    assert out["PostgreSQL"]["postings"] == 2 and out["Python"]["postings"] == 2
    assert out["PostgreSQL"]["share"] == round(2 / 3, 3)


def test_lexicon_fallback_finds_skills_but_not_substrings():
    assert set(A.lexicon_skills("Need Postgres, Power BI and k8s")) == {"PostgreSQL", "Power BI", "Kubernetes"}
    assert "R" not in A.lexicon_skills("Strong research background")


def test_confidence_thresholds_downgrade_and_cap():
    assert A.confidence(40)[0] == "High" and A.confidence(15)[0] == "Medium" and A.confidence(3)[0] == "Low"
    assert A.confidence(40, dispersion=0.9)[0] == "Medium"
    assert A.confidence(40, cap="Medium")[0] == "Medium"
