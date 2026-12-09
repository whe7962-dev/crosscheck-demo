"""读取一个案件目录：*.txt 笔录 + meta.json（需脱敏的人名）。"""
import json
from pathlib import Path

from .state import State, Transcript


def load_case(case_dir: str | Path) -> State:
    d = Path(case_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    files = sorted(d.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"{d} 里没有 .txt 笔录")
    transcripts = [
        Transcript(id=f"T{i + 1}", text=f.read_text(encoding="utf-8")) for i, f in enumerate(files)
    ]
    return State(
        case_title=meta.get("title", d.name),
        persons=[p["name"] for p in meta.get("persons", [])],
        transcripts=transcripts,
    )


def load_expected(case_dir: str | Path) -> dict:
    return json.loads((Path(case_dir) / "expected.json").read_text(encoding="utf-8"))
