"""流程中所有节点共享的状态。每个节点只写自己负责的字段。"""
from typing import TypedDict


class Transcript(TypedDict):
    id: str        # T1、T2……（不用文件名，文件名里有真名）
    text: str


class Chunk(TypedDict):
    chunk_id: str        # 例如 T2-Q3：第 2 份笔录第 3 个问答
    transcript_id: str
    speaker: str         # 脱敏后的被询问人编号
    q: str
    a: str


class Fact(TypedDict):
    chunk_id: str
    speaker: str
    time: str
    place: str
    people: list[str]
    action: str
    quote: str


class Citation(TypedDict):
    chunk_id: str        # 精确到问答对，例如 T2-Q2
    quote: str


class Finding(TypedDict):
    type: str            # 矛盾 / 歧义 / 缺口
    event: str
    detail: str
    citations: list[Citation]


class State(TypedDict, total=False):
    # 输入
    case_title: str
    persons: list[str]             # 需要脱敏的人名
    transcripts: list[Transcript]
    # ① 脱敏
    mapping: dict[str, str]        # 编号 → 真实信息，只在 ⑦ 用来还原，不进模型
    masked: list[Transcript]
    # ② 切片
    chunks: list[Chunk]
    # ③ 提取
    facts: list[Fact]
    # ④ 比对 / ⑤ 校验
    findings: list[Finding]
    attempts: int                  # 比对已做的次数
    verify_errors: list[str]       # 没通过校验的原因，退回 ④ 时作为反馈
    dropped: list[Finding]         # 重试用完后被删掉的疑点
    # ⑥ 人工确认
    review: list[bool]
    # ⑦ 报告
    final_findings: list[dict]
    report: str
