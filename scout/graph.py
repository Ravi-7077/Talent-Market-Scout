"""Graph definition.

START -> assess --(clear)--> plan --(approval on?)--> approve_plan -> fetch
           ^  \\--(unclear)--> clarify (interrupt) -+                 |
           +----------------------------------------+      fetch --(enough or retries used)--> prepare_analysis
                                                                 \\--(too few)--> broaden -> fetch
prepare_analysis --Send x N batches--> extract_skills (parallel) --> aggregate -> write_brief -> END
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes as N
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    for name, fn in [("assess", N.assess), ("clarify", N.clarify), ("plan", N.plan_search),
                     ("approve_plan", N.approve_plan), ("fetch", N.fetch), ("broaden", N.broaden),
                     ("prepare_analysis", N.prepare_analysis), ("extract_skills", N.extract_skills),
                     ("aggregate", N.aggregate), ("write_brief", N.write_brief)]:
        g.add_node(name, fn)
    g.add_edge(START, "assess")
    g.add_conditional_edges("assess", N.route_after_assess, {"plan": "plan", "clarify": "clarify"})
    g.add_edge("clarify", "assess")                      # loop: re-assess with the new answers
    g.add_conditional_edges("plan", N.route_after_plan, {"approve_plan": "approve_plan", "fetch": "fetch"})
    g.add_edge("approve_plan", "fetch")
    g.add_conditional_edges("fetch", N.route_enough, {"prepare_analysis": "prepare_analysis", "broaden": "broaden"})
    g.add_edge("broaden", "fetch")                       # loop: bounded by MAX_RETRIES in route_enough
    g.add_conditional_edges("prepare_analysis", N.fan_out, ["extract_skills", "aggregate"])
    g.add_edge("extract_skills", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
