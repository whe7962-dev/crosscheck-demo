"""评测：把系统找到的疑点和标准答案对比，算召回率和误报率。"""


def _text(f: dict) -> str:
    raw = f["event"] + f["detail"] + "".join(c["quote"] for c in f.get("citations", []))
    return "".join(raw.split())


def matches(f: dict, item: dict) -> bool:
    """疑点命中标准答案：每组关键词至少出现一个（不要求类型完全一致，类型另算）。"""
    t = _text(f)
    return all(any("".join(k.split()) in t for k in group) for group in item["keywords"])


def _one_to_one(findings: list[dict], exp: list[dict]) -> dict[int, int]:
    """一条疑点最多算命中一条标准答案（二分图最大匹配），避免一条笼统的疑点同时蹭到多条。"""
    owner: dict[int, int] = {}  # finding 下标 → 标准答案下标

    def try_assign(ei: int, seen: set[int]) -> bool:
        for fi, f in enumerate(findings):
            if fi in seen or not matches(f, exp[ei]):
                continue
            seen.add(fi)
            if fi not in owner or try_assign(owner[fi], seen):
                owner[fi] = ei
                return True
        return False

    for ei in range(len(exp)):
        try_assign(ei, set())
    return {ei: fi for fi, ei in owner.items()}


def score(findings: list[dict], expected: dict) -> dict:
    exp, ok_extra = expected["expected"], expected.get("acceptable", [])
    pairs = _one_to_one(findings, exp)  # 标准答案下标 → 命中它的疑点下标
    used = set(pairs.values())
    type_ok = [findings[fi]["type"] == exp[ei]["type"] for ei, fi in pairs.items()]
    false_pos = [f for i, f in enumerate(findings) if i not in used and not any(matches(f, e) for e in ok_extra)]
    return {
        "expected": len(exp),
        "found": len(pairs),
        "recall": len(pairs) / len(exp) if exp else None,
        "findings": len(findings),
        "false_positives": len(false_pos),
        "fp_rate": len(false_pos) / len(findings) if findings else 0.0,
        "type_accuracy": sum(type_ok) / len(type_ok) if type_ok else None,
        "missed": [e["topic"] for i, e in enumerate(exp) if i not in pairs],
        "false_positive_events": [f["event"] for f in false_pos],
    }
