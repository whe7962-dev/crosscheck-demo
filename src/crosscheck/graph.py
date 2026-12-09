"""把七个节点组装成状态机。只有「⑤ 校验」之后有分支，其余顺序固定。"""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import MAX_ATTEMPTS, make_nodes, route_after_verify
from .state import State


def build_graph(llm, max_attempts: int = MAX_ATTEMPTS, checkpointer=None):
    g = StateGraph(State)
    for name, fn in make_nodes(llm, max_attempts).items():
        g.add_node(name, fn)
    g.add_edge(START, "mask")
    g.add_edge("mask", "chunk")
    g.add_edge("chunk", "extract")
    g.add_edge("extract", "compare")
    g.add_edge("compare", "verify")
    g.add_conditional_edges("verify", route_after_verify, {"compare": "compare", "review": "review"})
    g.add_edge("review", "report")
    g.add_edge("report", END)
    # 保存每一步的进度：人工确认暂停后能从断点继续
    return g.compile(checkpointer=checkpointer or InMemorySaver())
