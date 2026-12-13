"""Synthetic postings for offline tests/demos (JOBS_PROVIDER=mock). NOT real data.
Messy on purpose: duplicates, irrelevant titles, hourly/monthly/predicted salaries, spelling variants."""
import hashlib
import random
from datetime import datetime, timedelta, timezone

_COMPANIES = ["Acme Analytics", "Globex", "Initech", "Umbrella Corp", "Hooli", "Stark Industries", "Wayne Tech",
              "Soylent", "Wonka Labs", "Cyberdyne", "Tyrell Corp", "Vandelay", "Pied Piper", "Massive Dynamic",
              "Oscorp", "Aperture", "Black Mesa", "Gringotts", "Dunder Mifflin", "Prestige Worldwide"]
_POOLS = {
    "data": ["Python", "SQL", "Excel", "Power BI", "PowerBI", "Tableau", "Statistics", "ETL", "R", "Looker"],
    "engineer": ["Python", "Java", "AWS", "Docker", "Kubernetes", "K8s", "Postgres", "PostgreSQL", "React",
                 "Node.js", "NodeJS", "CI/CD", "Git", "REST APIs", "Terraform"],
    "default": ["Communication", "Excel", "SAP", "Agile", "Jira", "Salesforce"],
}
_BASE = {"in": (600_000, 2_400_000), "us": (65_000, 170_000), "gb": (35_000, 95_000)}
_THIN = {"smalltown": 4}        # location -> pool size (to exercise the broaden loop)
_NOISE = ["Sales Executive", "Customer Support Associate", "Warehouse Operative", "Receptionist"]


def generate(what: str, where: str, country: str, max_days_old: int, max_pages: int, per_page: int = 50) -> list[dict]:
    seed = int(hashlib.md5(f"{what}|{where}|{country}".lower().encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    pool_n = _THIN.get(where.lower().strip(), rng.randint(60, 260))
    n = min(pool_n, max_pages * per_page)
    key = "data" if "data" in what.lower() else "engineer" if "engineer" in what.lower() or "developer" in what.lower() else "default"
    lo, hi = _BASE.get(country, (40_000, 120_000))
    now = datetime.now(timezone.utc)
    out: list[dict] = []
    for i in range(n):
        noisy = rng.random() < 0.06
        title = rng.choice(_NOISE) if noisy else f"{rng.choice(['', '', 'Senior ', 'Junior ', 'Lead '])}{what.title()}"
        skills = rng.sample(_POOLS[key], k=rng.randint(3, 6))
        pay_roll = rng.random()
        smin = smax = None
        predicted = "0"
        if pay_roll < 0.55:
            base = rng.uniform(lo, hi)
            smin, smax = round(base * 0.9), round(base * 1.1)
            kind = rng.random()
            if kind < 0.05:
                smin, smax = round(smin / 2080, 2), round(smax / 2080, 2)      # hourly
            elif kind < 0.08:
                smin, smax = round(smin / 12), round(smax / 12)                # monthly
            elif kind < 0.10:
                predicted = "1"
        out.append({
            "id": f"mock-{seed % 9999}-{i}", "title": title,
            "company": {"display_name": rng.choices(_COMPANIES, weights=range(len(_COMPANIES), 0, -1))[0]},
            "location": {"display_name": f"{where or 'Anywhere'}"},
            "salary_min": smin, "salary_max": smax, "salary_is_predicted": predicted,
            "created": (now - timedelta(days=rng.uniform(0, max_days_old))).isoformat(),
            "description": f"We are hiring a {title}. Requirements: {', '.join(skills)}. Join our team.",
            "redirect_url": f"https://example.invalid/job/{i}", "contract_time": "full_time",
        })
        if rng.random() < 0.06:                      # reposted duplicate under a new id
            dup = dict(out[-1]); dup["id"] = out[-1]["id"] + "-dup"; out.append(dup)
    return out
