"""Regenerate the two required sample runs into samples/.
    python scripts/run_samples.py            # real run: needs LLM + Adzuna keys in .env
    python scripts/run_samples.py --offline  # synthetic data + stand-in LLM (pipeline check only)"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("--offline", action="store_true")
args = ap.parse_args()
if args.offline:
    os.environ["SCOUT_OFFLINE"], os.environ["JOBS_PROVIDER"] = "1", "mock"

from scout.runner import run  # noqa: E402  (after env is set)


def scripted_user(payload: dict):
    """Stands in for a human: answers each question by topic."""
    if payload["type"] != "clarify":
        return {"approved": True}
    out = []
    for q in payload["questions"]:
        ql = q.lower()
        out.append("Software engineer" if any(w in ql for w in ("kind", "discipline", "type of", "which role"))
                   else "Austin" if any(w in ql for w in ("city", "state", "metro", "location", "area")) else "No preference")
    return out


SAMPLES = [("sample_1_clear_data_analyst_bangalore", "Data Analyst, Bangalore"),
           ("sample_2_ambiguous_engineer_texas", "Engineer, Texas")]
for name, request in SAMPLES:
    asked = []
    def ask(p):
        asked.append(p); return scripted_user(p)
    res = run(request, ask)
    d = ROOT / "samples" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "brief.json").write_text(json.dumps(res["brief"], indent=2, ensure_ascii=False))
    (d / "brief.md").write_text(res["brief_markdown"])
    (d / "questions.json").write_text(json.dumps(
        [{"questions": p["questions"], "answers": res["brief"]["run_notes"]["questions_asked"]} for p in asked], indent=2, ensure_ascii=False))
    print(f"{request!r}: {len(asked)} pause(s) -> {d}")
note = ("> **SYNTHETIC OUTPUT**: generated with `--offline` (stand-in model, fake postings) to verify the pipeline.\n"
        "> Run `python scripts/run_samples.py` with real keys to replace these with real-data samples.\n"
        if args.offline else "Generated with a real LLM and live Adzuna data.\n")
(ROOT / "samples" / "README.md").write_text("# Sample runs\n\n" + note +
    "\n* `sample_1_*`: clear request, goes straight through (no pause).\n"
    "* `sample_2_*`: ambiguous request; the agent pauses, asks questions, resumes. See `questions.json`.\n")
