"""Deterministic analytics. Design rule: the LLM never computes a number.
Code computes every statistic from the postings so each figure traces back to posting IDs."""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from . import config

# ----------------------------------------------------------------- titles / relevance
_STOP = {"and", "of", "the", "for", "in", "at", "a", "an", "-", "/", "&", "to", "with"}
_SENIORITY = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "entry", "associate",
              "graduate", "trainee", "intern", "head", "mid", "level", "i", "ii", "iii"}
_SENIOR_SET = {"senior", "sr", "lead", "principal", "staff", "head"}
_JUNIOR_SET = {"junior", "jr", "entry", "associate", "graduate", "trainee", "intern"}


def _stem(tok: str) -> str:
    return tok[:-1] if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") else tok


def tokens(text: str) -> set[str]:
    return {_stem(t) for t in re.findall(r"[a-z0-9+#.]+", (text or "").lower()) if t not in _STOP}


def relevance_score(title: str, variants: list[str]) -> float:
    """Share of a title variant's core tokens present in the posting title (best variant wins).
    Seniority words are ignored here; seniority is handled separately."""
    title_t = tokens(title)
    best = 0.0
    for v in variants:
        core = {t for t in tokens(v) if t not in _SENIORITY}
        if core:
            best = max(best, len(core & title_t) / len(core))
    return best


def seniority_matches(title: str, seniority: Optional[str]) -> bool:
    s = (seniority or "").lower()
    toks = tokens(title)
    if s.startswith("sen") or s in {"lead", "principal", "staff"}:
        return bool(toks & _SENIOR_SET)
    if s.startswith("jun") or s in {"entry", "entry-level", "graduate"}:
        return bool(toks & _JUNIOR_SET)
    return True


# ----------------------------------------------------------------- dedupe
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _has_pay(p: dict) -> bool:
    return bool(p.get("salary_min") or p.get("salary_max")) and not p.get("salary_predicted")


def dedupe(postings: list[dict]) -> list[dict]:
    """Remove repeats by API id, then by (title, company, location, start of description) -- the same ad reposted by
    several publishers. When duplicates differ, keep the one that discloses pay."""
    by_id: dict[str, dict] = {}
    for p in postings:
        by_id.setdefault(str(p.get("id")), p)
    by_key: dict[tuple, dict] = {}
    for p in by_id.values():
        key = (_norm(p.get("title")), _norm(p.get("company")), _norm(p.get("location")), _norm(p.get("description"))[:120])
        cur = by_key.get(key)
        if cur is None or (_has_pay(p) and not _has_pay(cur)):
            by_key[key] = p
    return list(by_key.values())


# ----------------------------------------------------------------- salary
# (hourly_below, monthly_below) per currency: values under the first are hourly, under the second
# monthly, otherwise annual. Heuristic -- Adzuna mostly reports annual figures, but not always.
_PERIOD_RULES = {"INR": (2000, 60000)}
_DEFAULT_RULE = (200, 12000)
HOURS_PER_YEAR = 2080


def annualise(value: float, currency: str, ref: Optional[float] = None) -> tuple[float, str]:
    """Convert a pay figure to an annual amount. `ref` (the posting's other bound / midpoint) decides
    the period so min and max of one posting are always scaled consistently."""
    hourly, monthly = _PERIOD_RULES.get(currency, _DEFAULT_RULE)
    probe = ref if ref is not None else value
    if probe < hourly:
        return value * HOURS_PER_YEAR, "hourly"
    if probe < monthly:
        return value * 12, "monthly"
    return value, "annual"


def posting_annual_pay(p: dict, currency: str) -> Optional[dict]:
    """Return {'mid', 'min', 'max', 'period'} annualised, or None if pay is undisclosed.
    Predicted salaries (Adzuna's own estimate) count as undisclosed: they are not employer evidence."""
    if not _has_pay(p):
        return None
    lo, hi = p.get("salary_min"), p.get("salary_max")
    vals = [float(v) for v in (lo, hi) if v]
    ref = sum(vals) / len(vals)
    a_lo, period = annualise(float(lo or hi), currency, ref)
    a_hi, _ = annualise(float(hi or lo), currency, ref)
    return {"min": a_lo, "max": a_hi, "mid": (a_lo + a_hi) / 2, "period": period}


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty")
    k = (len(sorted_vals) - 1) * q
    f, c = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


# ----------------------------------------------------------------- skills
_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "power-bi": "Power BI",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "reactjs": "React", "react.js": "React", "react": "React",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "scikit-learn": "scikit-learn",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "microsoft azure": "Azure",
    "mssql": "SQL Server", "sql server": "SQL Server", "ms sql": "SQL Server",
    "mysql": "MySQL", "golang": "Go", "c sharp": "C#", "c#": "C#", "c++": "C++",
    "genai": "Generative AI", "gen ai": "Generative AI", "generative ai": "Generative AI",
    "python3": "Python", "python": "Python", "sql": "SQL", "tableau": "Tableau", "looker": "Looker",
    "java": "Java", "docker": "Docker", "git": "Git", "etl": "ETL", "spark": "Spark",
    "pyspark": "Spark", "apache spark": "Spark", "airflow": "Airflow", "dbt": "dbt",
    "pandas": "Pandas", "numpy": "NumPy", "statistics": "Statistics", "r": "R",
    "snowflake": "Snowflake", "bigquery": "BigQuery", "redshift": "Redshift", "terraform": "Terraform",
    "jenkins": "Jenkins", "ci/cd": "CI/CD", "rest apis": "REST APIs", "rest api": "REST APIs",
    "graphql": "GraphQL", "mongodb": "MongoDB", "redis": "Redis", "kafka": "Kafka", "linux": "Linux",
    "django": "Django", "flask": "Flask", "fastapi": "FastAPI", "spring boot": "Spring Boot",
    "angular": "Angular", "vue": "Vue.js", "vue.js": "Vue.js", "tensorflow": "TensorFlow",
    "pytorch": "PyTorch", "nlp": "NLP", "autocad": "AutoCAD", "sap": "SAP", "jira": "Jira",
    "agile": "Agile", "scrum": "Scrum", "salesforce": "Salesforce",
}
# Lexicon used by the no-LLM fallback extractor: every alias key is searched for as a whole word.
_LEXICON_RE = re.compile(
    r"(?<![A-Za-z0-9+#.])(" + "|".join(sorted(map(re.escape, _ALIASES), key=len, reverse=True)) + r")(?![A-Za-z0-9+#])",
    re.IGNORECASE,
)


def canonical_skill(raw: str) -> str:
    key = re.sub(r"\s+", " ", (raw or "").strip().strip(".,;:()[]").lower())
    return _ALIASES.get(key, (raw or "").strip().strip(".,;:()[]"))


def lexicon_skills(text: str) -> list[str]:
    """Deterministic fallback: dictionary match. Lower recall than the LLM, but never fails."""
    return sorted({canonical_skill(m.group(1)) for m in _LEXICON_RE.finditer(text or "")})


def count_skills(skill_rows: list[dict], n_postings: int) -> list[dict]:
    """Count each skill ONCE PER POSTING after merging spelling variants."""
    per_posting: dict[str, set[str]] = {}
    for row in skill_rows:
        per_posting.setdefault(str(row["job_id"]), set()).update(
            s for s in (canonical_skill(x) for x in row.get("skills", [])) if s)
    counts: Counter = Counter()
    evidence: dict[str, list[str]] = {}
    for jid, skills in per_posting.items():
        for s in skills:
            counts[s] += 1
            evidence.setdefault(s, []).append(jid)
    denom = max(len(per_posting), 1)
    return [{"skill": s, "postings": c, "share": round(c / denom, 3), "evidence_job_ids": evidence[s][:5]}
            for s, c in counts.most_common(15)]


# ----------------------------------------------------------------- market stats
def _age_days(created: Optional[str], now: datetime) -> Optional[float]:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max((now - dt).total_seconds() / 86400, 0)
    except ValueError:
        return None


def market_stats(postings: list[dict], currency: str, now: Optional[datetime] = None) -> dict:
    """Demand and compensation numbers computed from the relevant, deduplicated postings."""
    now = now or datetime.now(timezone.utc)
    n = len(postings)
    # ---- demand
    ages = sorted(a for a in (_age_days(p.get("created"), now) for p in postings) if a is not None)
    employers = Counter(p.get("company") or "Unknown" for p in postings)
    top = employers.most_common(10)
    demand = {
        "n_relevant": n,
        "n_employers": len(employers),
        "top_employers": [{"employer": e, "postings": c} for e, c in top],
        "top3_share": round(sum(c for _, c in top[:3]) / n, 3) if n else 0,
        "median_age_days": round(percentile(ages, 0.5), 1) if ages else None,
        "share_last_7d": round(sum(a <= 7 for a in ages) / len(ages), 3) if ages else None,
        "share_last_14d": round(sum(a <= 14 for a in ages) / len(ages), 3) if ages else None,
        "evidence_job_ids": [p["id"] for p in postings[:5]],
    }
    # ---- compensation
    rows = [(p["id"], posting_annual_pay(p, currency)) for p in postings]
    pay = [(i, r) for i, r in rows if r]
    n_pred = sum(1 for p in postings if p.get("salary_predicted") and (p.get("salary_min") or p.get("salary_max")))
    excluded = 0
    comp: dict = {"currency": currency, "period": "year", "n_disclosed": len(pay),
                  "disclosure_share": round(len(pay) / n, 3) if n else 0,
                  "n_predicted_ignored": n_pred, "n_outliers_excluded": 0, "n_converted": 0}
    if pay:
        comp["n_converted"] = sum(1 for _, r in pay if r["period"] != "annual")
        mids = sorted(r["mid"] for _, r in pay)
        if len(mids) >= 8:  # drop unit errors: anything 5x above/below the median
            med = percentile(mids, 0.5)
            kept = [(i, r) for i, r in pay if med / 5 <= r["mid"] <= med * 5]
            excluded = len(pay) - len(kept)
            pay = kept
        mids = sorted(r["mid"] for _, r in pay)
        p25, med, p75 = (percentile(mids, q) for q in (0.25, 0.5, 0.75))
        comp.update({"n_used": len(mids), "n_outliers_excluded": excluded, "p25": round(p25),
                     "median": round(med), "p75": round(p75), "min": round(mids[0]), "max": round(mids[-1]),
                     "dispersion": round((p75 - p25) / med, 3) if med else None,
                     "evidence_job_ids": [i for i, _ in pay[:5]]})
    return {"demand": demand, "compensation": comp}


# ----------------------------------------------------------------- confidence
_ORDER = ["Low", "Medium", "High"]


def confidence(n: int, *, dispersion: Optional[float] = None, cap: Optional[str] = None,
               cap_reason: str = "data-quality limit") -> tuple[str, str]:
    """Rule-based confidence. Base level from sample size; downgraded one level when evidence is mixed
    (wide pay spread); capped when search scope or data quality weakens the evidence."""
    level = 2 if n >= config.CONF_HIGH_N else 1 if n >= config.CONF_MED_N else 0
    why = [f"{n} postings (High >= {config.CONF_HIGH_N}, Medium >= {config.CONF_MED_N})"]
    if dispersion is not None and dispersion > config.DISPERSION_LIMIT and level > 0:
        level -= 1
        why.append(f"pay spread is wide (IQR/median {dispersion:.2f} > {config.DISPERSION_LIMIT})")
    if cap and _ORDER.index(cap) < level:
        level = _ORDER.index(cap)
        why.append(f"capped at {cap}: {cap_reason}")
    return _ORDER[level], "; ".join(why)



def fmt_money(v: float, currency: str) -> str:
    return f"{currency} {v:,.0f}"
