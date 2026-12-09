"""模型客户端：DeepSeek / 通义千问（都走 OpenAI 兼容接口），以及不联网的离线假模型。"""
import json
import os
import re
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import AliasChoices, BaseModel, Field, ValidationError

# 两家都走 OpenAI 兼容接口，换家只需改 .env 里的 LLM_PROVIDER
PROVIDERS = {
    "deepseek": {"base_url": "https://api.deepseek.com", "key_env": "DEEPSEEK_API_KEY", "model": "deepseek-chat", "model_env": "DEEPSEEK_MODEL"},
    "qwen": {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "key_env": "DASHSCOPE_API_KEY", "model": "qwen-plus", "model_env": "QWEN_MODEL"},
}


# ---------- 模型输出的格式约束 ----------
class FactOut(BaseModel):
    chunk_id: str
    time: str = ""
    place: str = ""
    people: list[str] = []
    action: str = ""
    quote: str = ""


class FactsOut(BaseModel):
    facts: list[FactOut] = []


class CitationOut(BaseModel):
    # 兼容模型偶尔写成 transcript_id；是否真的存在由 ⑤ 校验判断
    chunk_id: str = Field(validation_alias=AliasChoices("chunk_id", "transcript_id"))
    quote: str


class FindingOut(BaseModel):
    type: Literal["矛盾", "歧义", "缺口"]
    event: str
    detail: str
    citations: list[CitationOut] = []


class FindingsOut(BaseModel):
    findings: list[FindingOut] = []


# ---------- 客户端 ----------
def get_llm():
    from langchain_openai import ChatOpenAI

    load_dotenv()
    name = os.getenv("LLM_PROVIDER", "deepseek").lower()
    if name not in PROVIDERS:
        raise SystemExit(f"LLM_PROVIDER 只支持 {list(PROVIDERS)}，当前是 {name!r}")
    p = PROVIDERS[name]
    key = os.getenv(p["key_env"])
    if not key or key.startswith("sk-xxxx"):
        raise SystemExit(f"没有找到 {p['key_env']}：请复制 .env.example 为 .env 并填入 Key，或加 --mock 离线运行。")
    llm = ChatOpenAI(
        model=os.getenv(p["model_env"], p["model"]),
        base_url=p["base_url"],
        api_key=key,
        temperature=0.1,   # 低温：要的是稳定、可复现，不是发散
        timeout=120,
        max_retries=2,
    )
    return llm.bind(response_format={"type": "json_object"})


def model_name() -> str:
    load_dotenv()
    name = os.getenv("LLM_PROVIDER", "deepseek").lower()
    p = PROVIDERS.get(name, PROVIDERS["deepseek"])
    return os.getenv(p["model_env"], p["model"])


def _strip_fence(s: str) -> str:
    s = s.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.S)
    return m.group(1) if m else s


def call_json(llm, system: str, user: str, schema: type[BaseModel]) -> BaseModel:
    """调用模型并校验 JSON 格式；格式不对时把错误告诉模型，重试 1 次。"""
    msgs = [SystemMessage(system), HumanMessage(user)]
    last_err = None
    for _ in range(2):
        resp = llm.invoke(msgs)
        try:
            return schema.model_validate_json(_strip_fence(resp.content))
        except (ValidationError, ValueError) as e:
            last_err = e
            msgs += [resp, HumanMessage(f"你的输出不是合法 JSON 或字段不符合要求：{e}\n请只输出符合格式的 JSON。")]
    raise RuntimeError(f"模型连续两次输出格式错误：{last_err}")


# ---------- 离线假模型 ----------
_CHUNK_RE = re.compile(r"\[(T\d+-Q\d+)\][^\n]*\n问：[^\n]*\n答：([^\n]*)")
_FAKE_QUOTE = "他当时喝醉了，什么都记不清"


class MockLLM:
    """不联网的假模型，只用来验证流程能否跑通，**不代表真实效果**。

    - 提取：把每个回答整句当作要素
    - 比对：按标准答案的关键词在原文里找句子拼出疑点；
      第一次故意多给一条编造引用，用来演示「校验不通过 → 退回重做」的循环
    """

    def __init__(self, expected: dict | None = None):
        self.expected = (expected or {}).get("expected", [])
        self.compare_calls = 0

    def invoke(self, messages):
        system, user = messages[0].content, messages[1].content
        if "[TASK:extract]" in system:
            facts = [
                {"chunk_id": m.group(1), "action": m.group(2), "quote": m.group(2)}
                for m in _CHUNK_RE.finditer(user)
            ]
            return AIMessage(json.dumps({"facts": facts}, ensure_ascii=False))
        if "[TASK:compare]" in system:
            self.compare_calls += 1
            answers = [(m.group(1), m.group(2)) for m in _CHUNK_RE.finditer(user)]
            findings = []
            for item in self.expected:
                cites = []
                for group in item["keywords"]:
                    for tid, ans in answers:
                        if any(k in "".join(ans.split()) for k in group):
                            c = {"chunk_id": tid, "quote": ans}
                            if c not in cites:
                                cites.append(c)
                            break
                findings.append(
                    {"type": item["type"], "event": item["topic"], "detail": f"（离线演示）{item['topic']}", "citations": cites}
                )
            if self.compare_calls == 1:
                findings.append(
                    {"type": "矛盾", "event": "（编造）醉酒", "detail": "演示用的编造疑点",
                     "citations": [{"chunk_id": "T1-Q1", "quote": _FAKE_QUOTE}]}
                )
            return AIMessage(json.dumps({"findings": findings}, ensure_ascii=False))
        raise ValueError("MockLLM 不认识这个任务")
