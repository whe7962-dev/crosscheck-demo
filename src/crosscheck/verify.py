"""⑤ 引用校验：程序逐字核对模型引用的原文，不信任模型的自我声明。"""
from .state import Chunk, Finding


def _norm(s: str) -> str:
    # 只忽略空白差异（模型常把「8 点」写成「8点」），其余必须逐字一致
    return "".join(s.split())


def check_findings(findings: list[Finding], chunks: list[Chunk]) -> list[list[str]]:
    """逐条核对：引用的问答对必须存在，quote 必须逐字出现在那一问里。

    返回与 findings 等长的列表，每项是该疑点的错误原因（空列表 = 通过）。
    """
    texts = {c["chunk_id"]: _norm(c["q"] + c["a"]) for c in chunks}
    results = []
    for f in findings:
        errs = []
        if not f.get("citations"):
            errs.append("没有给出任何原文引用")
        for c in f.get("citations", []):
            cid, quote = c.get("chunk_id", ""), c.get("quote", "")
            if cid not in texts:
                errs.append(f"问答编号 {cid!r} 不存在，应填问答前方括号里的编号，如 T1-Q2")
            elif len(_norm(quote)) < 2:
                errs.append(f"{cid} 的引用太短：{quote!r}")
            elif _norm(quote) not in texts[cid]:
                errs.append(f"{cid} 里找不到这句原文：{quote!r}")
        results.append(errs)
    return results
