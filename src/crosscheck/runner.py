"""跑一遍完整流程：逐步打印进度，遇到人工确认就暂停询问。CLI 和评测共用。"""
import uuid
from typing import Callable

from langgraph.types import Command

from .state import State

LABELS = {
    "mask": "① 脱敏    [程序]",
    "chunk": "② 切片    [程序]",
    "extract": "③ 提取    [模型]",
    "compare": "④ 比对    [模型]",
    "verify": "⑤ 引用校验 [程序]",
    "review": "⑥ 人工确认 [人]",
    "report": "⑦ 出报告   [程序]",
}


def describe(node: str, upd: dict) -> str:
    if node == "mask":
        return f"替换了 {len(upd["mapping"])} 个人名 / 电话"
    if node == "chunk":
        return f"切出 {len(upd['chunks'])} 个问答对"
    if node == "extract":
        return f"抽出 {len(upd['facts'])} 条要素"
    if node == "compare":
        return f"第 {upd['attempts']} 次，找到 {len(upd['findings'])} 条疑点"
    if node == "verify":
        if upd.get("verify_errors"):
            return f"{len(upd['verify_errors'])} 条疑点的引用在原文里找不到 → 退回 ④ 重做"
        if upd.get("dropped"):
            return f"重试次数用完，删除 {len(upd['dropped'])} 条无出处疑点"
        return "全部引用都能在原文里逐字找到"
    if node == "review":
        r = upd.get("review", [])
        return f"确认 {sum(r)} 条，驳回 {len(r) - sum(r)} 条"
    if node == "report":
        return "已生成"
    return ""


def run(graph, state: State, decide: Callable[[dict], list[bool]], log: Callable[[str], None] = print) -> dict:
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    payload = state
    while True:
        pending = None
        for update in graph.stream(payload, config, stream_mode="updates"):
            for node, upd in update.items():
                if node == "__interrupt__":
                    pending = upd[0].value
                elif upd:
                    log(f"{LABELS.get(node, node)}  {describe(node, upd)}")
        if pending is None:
            return graph.get_state(config).values
        payload = Command(resume=decide(pending))
