"""Drive the graph, handling pauses. Shared by the CLI, tests and the Streamlit UI."""
import uuid
from typing import Callable

from langgraph.types import Command

from .graph import build_graph


def run(raw_request: str, ask: Callable[[dict], object], *, approve_plan: bool = False, graph=None,
        thread_id: str | None = None, country: str | None = None, fetch_full_descriptions: bool = True) -> dict:
    """`ask(payload)` is called at every pause with the interrupt payload and must return the user's reply."""
    graph = graph or build_graph()
    cfg = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}, "recursion_limit": 60}
    init_state: dict = {
        "raw_request": raw_request,
        "require_plan_approval": approve_plan,
        "fetch_full_descriptions": fetch_full_descriptions,
    }
    if country:
        init_state["country"] = country.lower().strip()
    result = graph.invoke(init_state, cfg)
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        result = graph.invoke(Command(resume=ask(payload)), cfg)   # same thread_id -> resumes the paused run
    return result
