"""七个节点。① ② ⑤ ⑦ 是程序，③ ④ 是模型，⑥ 是人。"""
import json

from langgraph.types import interrupt

from . import prompts
from .chunking import chunk_transcript
from .llm import FactsOut, FindingsOut, call_json
from .masking import mask, unmask
from .state import State, Transcript
from .verify import check_findings

MAX_ATTEMPTS = 3  # 比对最多做 3 次 = 首次 + 重做 2 次。停止条件：不无限循环、不无限花钱


def make_nodes(llm, max_attempts: int = MAX_ATTEMPTS):
    # ① 脱敏 [程序]
    def mask_node(state: State):
        texts, mapping = mask([t["text"] for t in state["transcripts"]], state.get("persons", []))
        masked = [Transcript(id=t["id"], text=x) for t, x in zip(state["transcripts"], texts)]
        return {"masked": masked, "mapping": mapping}

    # ② 切片 [程序]
    def chunk_node(state: State):
        return {"chunks": [c for t in state["masked"] for c in chunk_transcript(t)]}

    # ③ 提取 [模型]：逐份笔录调用，模型只看到脱敏后的问答
    def extract_node(state: State):
        by_id = {c["chunk_id"]: c for c in state["chunks"]}
        facts = []
        for t in state["masked"]:
            chunks = [c for c in state["chunks"] if c["transcript_id"] == t["id"]]
            out = call_json(llm, prompts.EXTRACT_SYSTEM, prompts.extract_user(chunks), FactsOut)
            for f in out.facts:
                if f.chunk_id in by_id:  # 模型编出来的 chunk_id 直接丢弃
                    facts.append({**f.model_dump(), "speaker": by_id[f.chunk_id]["speaker"]})
        return {"facts": facts}

    # ④ 比对 [模型]：如果是退回重做，会带上一次的校验错误
    def compare_node(state: State):
        facts_json = json.dumps(state["facts"], ensure_ascii=False)
        user = prompts.compare_user(facts_json, state["chunks"], state.get("verify_errors", []))
        out = call_json(llm, prompts.COMPARE_SYSTEM, user, FindingsOut)
        return {
            "findings": [f.model_dump() for f in out.findings],
            "attempts": state.get("attempts", 0) + 1,
        }

    # ⑤ 引用校验 [程序]
    def verify_node(state: State):
        results = check_findings(state["findings"], state["chunks"])
        failed = [(f, errs) for f, errs in zip(state["findings"], results) if errs]
        if not failed:
            return {"verify_errors": []}
        if state["attempts"] >= max_attempts:
            # 重试用完：删掉没通过的，不让无出处的结论进报告
            passed = [f for f, errs in zip(state["findings"], results) if not errs]
            return {"findings": passed, "dropped": [f for f, _ in failed], "verify_errors": []}
        return {"verify_errors": [f"疑点「{f['event']}」：{'；'.join(errs)}" for f, errs in failed]}

    # ⑥ 人工确认 [人]：流程在这里暂停，等人逐条确认后才继续
    def review_node(state: State):
        if not state["findings"]:
            return {"review": []}
        shown = [_restore(f, state) for f in state["findings"]]
        decisions = interrupt({"case": state.get("case_title", ""), "findings": shown})
        if not isinstance(decisions, list) or len(decisions) != len(shown):
            raise ValueError("人工确认结果数量和疑点数量不一致")
        return {"review": [bool(d) for d in decisions]}

    # ⑦ 出报告 [程序]：编号还原成真名，只在这一步发生
    def report_node(state: State):
        final = []
        for f, ok in zip(state["findings"], state.get("review", [])):
            final.append({**_restore(f, state), "status": "已确认" if ok else "已驳回"})
        for f in state.get("dropped", []):
            final.append({**_restore(f, state), "status": "引用校验未通过，已删除"})
        return {"final_findings": final, "report": _render(state, final)}

    return {
        "mask": mask_node,
        "chunk": chunk_node,
        "extract": extract_node,
        "compare": compare_node,
        "verify": verify_node,
        "review": review_node,
        "report": report_node,
    }


def route_after_verify(state: State) -> str:
    return "compare" if state.get("verify_errors") else "review"


def _where(chunk_id: str, state: State) -> str:
    """T2-Q3 → 「李国强 · 第 3 问」，供人回查原文。"""
    c = next((c for c in state.get("chunks", []) if c["chunk_id"] == chunk_id), None)
    if c is None:
        return f"{chunk_id}（编号不存在）"
    return f"{unmask(c['speaker'], state['mapping'])} · 第 {chunk_id.split('-Q')[1]} 问"


def _restore(f: dict, state: State) -> dict:
    m = state["mapping"]
    return {
        "type": f["type"],
        "event": unmask(f["event"], m),
        "detail": unmask(f["detail"], m),
        "citations": [
            {"chunk_id": c["chunk_id"], "where": _where(c["chunk_id"], state), "quote": unmask(c["quote"], m)}
            for c in f.get("citations", [])
        ],
    }


def _render(state: State, final: list[dict]) -> str:
    lines = [f"# 阅卷辅助报告：{state.get('case_title', '')}", ""]
    lines.append("> 本报告由模型辅助生成，仅列出需要回查原文的疑点，**不做事实认定**。")
    lines.append(f"> 比对共进行 {state.get('attempts', 0)} 次；所有引用均经程序逐字核对。")
    lines.append("")
    for status in ["已确认", "已驳回", "引用校验未通过，已删除"]:
        items = [f for f in final if f["status"] == status]
        if not items:
            continue
        lines += [f"## {status}（{len(items)} 条）", ""]
        for i, f in enumerate(items, 1):
            lines.append(f"### {i}. 【{f['type']}】{f['event']}")
            lines.append(f["detail"])
            lines.append("")
            for c in f["citations"]:
                lines.append(f"- {c['where']}：「{c['quote']}」")
            lines.append("")
    if not final:
        lines.append("没有发现需要回查的疑点。")
    return "\n".join(lines)
