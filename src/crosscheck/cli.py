"""命令行入口。

  crosscheck run data/cases/case01           真实运行（需要 .env 里的 DeepSeek 或通义千问 Key）
  crosscheck run data/cases/case01 --mock    离线运行，验证流程
  crosscheck run data/cases/case01 --yes     人工确认环节全部自动通过
  crosscheck graph                           输出流程图（Mermaid）
"""
import argparse
from pathlib import Path

from .case import load_case, load_expected
from .graph import build_graph
from .llm import MockLLM, get_llm
from .runner import run


def make_llm(case_dir: str, mock: bool):
    if not mock:
        return get_llm()
    p = Path(case_dir) / "expected.json"
    return MockLLM(load_expected(case_dir) if p.exists() else None)


def ask_human(payload: dict) -> list[bool]:
    print(f"\n—— ⑥ 人工确认：{payload['case']}，共 {len(payload['findings'])} 条疑点 ——")
    decisions = []
    for i, f in enumerate(payload["findings"], 1):
        print(f"\n[{i}] 【{f['type']}】{f['event']}\n    {f['detail']}")
        for c in f["citations"]:
            print(f"    · {c['where']}：「{c['quote']}」")
        ans = input("    确认这条疑点？[Y/n] ").strip().lower()
        decisions.append(ans not in ("n", "no", "否"))
    print()
    return decisions


def main(argv=None):
    ap = argparse.ArgumentParser(prog="crosscheck", description="笔录交叉比对小助手（LangGraph 演示）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="跑一个案件")
    r.add_argument("case_dir")
    r.add_argument("--mock", action="store_true", help="离线假模型，不调用 API")
    r.add_argument("--yes", action="store_true", help="人工确认全部自动通过")
    r.add_argument("-o", "--out", help="报告保存路径（默认：报告_<案件目录名>.md）")
    gp = sub.add_parser("graph", help="输出流程图（Mermaid）")
    gp.add_argument("-o", "--out", default="docs/graph.md")
    args = ap.parse_args(argv)

    if args.cmd == "graph":
        mermaid = build_graph(MockLLM()).get_graph().draw_mermaid()
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("# 流程图（由 LangGraph 自动生成）\n\n```mermaid\n" + mermaid + "```\n", encoding="utf-8")
        print(f"流程图已写入 {args.out}")
        return

    graph = build_graph(make_llm(args.case_dir, args.mock))
    decide = (lambda p: [True] * len(p["findings"])) if args.yes else ask_human
    final = run(graph, load_case(args.case_dir), decide)
    out = Path(args.out or f"报告_{Path(args.case_dir).name}.md")
    out.write_text(final["report"], encoding="utf-8")
    print(f"\n报告已保存：{out}")
