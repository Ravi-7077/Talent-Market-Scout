"""Typed graph state. Fields that several nodes append to use reducers; the rest are last-write-wins."""
import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # --- input ---
    raw_request: str                 # what the user typed, e.g. "Engineer, Texas"
    require_plan_approval: bool      # enables the second human pause
    country: str                     # optional explicit Adzuna 2-letter country code
    fetch_full_descriptions: bool    # whether to enrich truncated snippets from posting URLs
    # --- intake / clarification ---
    request: dict                    # HiringRequest.model_dump()
    is_clear: bool                   # drives routing decision #1
    pending_questions: list[str]     # shown to the user at the pause
    qa: Annotated[list[dict], operator.add]          # [{question, answer}] accumulated across rounds
    clarify_rounds: int              # loop guard for vague answers
    assumptions: Annotated[list[str], operator.add]
    # --- plan + gather ---
    plan: dict                       # SearchPlan.model_dump()
    retries: int                     # broaden attempts used (max 2)
    postings: list[dict]             # deduplicated postings (all fetches merged)
    raw_fetched: int                 # postings returned by the API before dedupe
    relevant_count: int              # drives routing decision #2
    api_errors: Annotated[list[str], operator.add]
    # --- analysis (map-reduce) ---
    relevant: list[dict]             # postings selected for analysis
    skill_rows: Annotated[list[dict], operator.add]  # merged output of parallel batches
    warnings: Annotated[list[str], operator.add]
    stats: dict                      # all computed numbers
    # --- output ---
    brief: dict
    brief_markdown: str
