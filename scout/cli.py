"""CLI: python -m scout.cli "Engineer, Texas" [--approve-plan] [--out runs/]"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from .runner import run


def _ask(payload: dict):
    if payload["type"] == "clarify":
        print("\nI need a bit more information:")
        return [input(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]
    print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
    raw = input("Approve? [Enter = yes, or JSON edits e.g. {\"max_days_old\": 14}] > ").strip()
    return json.loads(raw) if raw.startswith("{") else {"approved": True}


def save(result: dict, out: Path, raw: str) -> Path:
    d = out / f"{datetime.now():%Y%m%d-%H%M%S}-{re.sub(r'[^a-z0-9]+', '-', raw.lower()).strip('-')[:40]}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "brief.json").write_text(json.dumps(result["brief"], indent=2, ensure_ascii=False))
    (d / "brief.md").write_text(result["brief_markdown"])
    (d / "questions.json").write_text(json.dumps(result["brief"]["run_notes"]["questions_asked"], indent=2, ensure_ascii=False))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--approve-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--country", default=None, help="2-letter Adzuna country code (e.g. in, us, gb, de)")
    ap.add_argument("--no-web-enrich", action="store_true", help="skip fetching full job descriptions from posting URLs")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    res = run(a.request, _ask, approve_plan=a.approve_plan, country=a.country,
              fetch_full_descriptions=not a.no_web_enrich)
    print("\n" + res["brief_markdown"])
    print(f"Saved to {save(res, Path(a.out), a.request)}")


if __name__ == "__main__":
    main()
