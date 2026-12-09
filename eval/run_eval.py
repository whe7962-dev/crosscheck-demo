"""跑完 data/cases 下所有案件，和标准答案对比，输出召回率、误报率等指标。

  uv run python eval/run_eval.py          真实模型（需要 Key）
  uv run python eval/run_eval.py --mock   离线假模型：只验证评测流程本身，数字没有意义
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

from crosscheck.case import load_case, load_expected
from crosscheck.cli import make_llm
from crosscheck.evaluate import score
from crosscheck.graph import build_graph
from crosscheck.llm import model_name
from crosscheck.runner import run

ROOT = Path(__file__).resolve().parent.parent


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({a / b:.0%})" if b else f"{a}/{b} (-)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    rows, totals = [], {"expected": 0, "found": 0, "findings": 0, "false_positives": 0}
    for case_dir in sorted((ROOT / "data/cases").iterdir()):
        if not (case_dir / "expected.json").exists():
            continue
        print(f"\n===== {case_dir.name} =====")
        graph = build_graph(make_llm(str(case_dir), args.mock))
        final = run(graph, load_case(case_dir), decide=lambda p: [True] * len(p["findings"]))
        kept = [f for f in final["final_findings"] if f["status"] == "已确认"]
        s = score(kept, load_expected(case_dir))
        s.update(case=case_dir.name, title=final["case_title"], attempts=final["attempts"],
                 dropped=len(final.get("dropped", [])))
        rows.append(s)
        for k in totals:
            totals[k] += s[k]

    recall = totals["found"] / totals["expected"] if totals["expected"] else 0
    fp = totals["false_positives"] / totals["findings"] if totals["findings"] else 0
    mode = "离线假模型（数字无意义，只验证流程）" if args.mock else model_name()
    lines = [
        f"# 评测结果 · {dt.datetime.now():%Y-%m-%d %H:%M} · {mode}",
        "",
        "| 案件 | 召回率 | 误报率 | 类型一致率 | 比对次数 | 删除无出处疑点 | 漏掉的 | 误报的 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in rows:
        lines.append(
            f"| {s['title']} | {_pct(s['found'], s['expected'])} | {_pct(s['false_positives'], s['findings'])} "
            f"| {'-' if s['type_accuracy'] is None else format(s['type_accuracy'], '.0%')} | {s['attempts']} | {s['dropped']} | {'、'.join(s['missed']) or '-'} | {'、'.join(s['false_positive_events']) or '-'} |"
        )
    lines += ["", f"**总体：召回率 {recall:.0%}（{totals['found']}/{totals['expected']}），误报率 {fp:.0%}（{totals['false_positives']}/{totals['findings']}）**"]
    md = "\n".join(lines)
    print("\n" + md)
    out = ROOT / "eval/results" / f"{dt.datetime.now():%Y%m%d-%H%M%S}{'-mock' if args.mock else ''}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md + "\n", encoding="utf-8")
    print(f"\n结果已保存：{out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
