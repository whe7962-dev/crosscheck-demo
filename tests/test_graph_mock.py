"""用离线假模型跑完整状态机，验证分支、循环、停止条件和人工确认。"""
import json
from pathlib import Path

from langchain_core.messages import AIMessage

from crosscheck.case import load_case, load_expected
from crosscheck.graph import build_graph
from crosscheck.llm import MockLLM
from crosscheck.runner import run

CASE = Path(__file__).resolve().parent.parent / "data/cases/case01"


def test_retry_loop_then_pass_and_human_reject():
    graph = build_graph(MockLLM(load_expected(CASE)))
    # 人工驳回第一条，其余确认
    final = run(graph, load_case(CASE), decide=lambda p: [False] + [True] * (len(p["findings"]) - 1), log=lambda _: None)
    assert final["attempts"] == 2  # 第一次有编造引用 → 退回重做一次
    statuses = [f["status"] for f in final["final_findings"]]
    assert statuses.count("已驳回") == 1 and "引用校验未通过，已删除" not in statuses
    assert "张晓雯" in final["report"]  # 报告里已还原真名


class AlwaysFabricates(MockLLM):
    """比对时永远编造引用，用来验证停止条件。"""

    def invoke(self, messages):
        if "[TASK:compare]" in messages[0].content:
            self.compare_calls += 1
            bad = {"type": "矛盾", "event": "编造", "detail": "", "citations": [{"chunk_id": "T1-Q1", "quote": "原文里没有这句"}]}
            return AIMessage(json.dumps({"findings": [bad]}, ensure_ascii=False))
        return super().invoke(messages)


def test_stop_condition_drops_unverifiable_findings():
    llm = AlwaysFabricates()
    final = run(build_graph(llm, max_attempts=3), load_case(CASE), decide=lambda p: [True] * len(p["findings"]), log=lambda _: None)
    assert llm.compare_calls == 3  # 首次 + 重做 2 次，然后停下
    assert final["final_findings"][0]["status"] == "引用校验未通过，已删除"


def test_model_never_sees_real_names():
    seen = []

    class Spy(MockLLM):
        def invoke(self, messages):
            seen.append(messages[1].content)
            return super().invoke(messages)

    run(build_graph(Spy(load_expected(CASE))), load_case(CASE), decide=lambda p: [True] * len(p["findings"]), log=lambda _: None)
    blob = "".join(seen)
    assert seen and all(n not in blob for n in ["张晓雯", "李国强", "王海", "13812345678"])
