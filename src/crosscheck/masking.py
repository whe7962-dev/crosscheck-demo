"""① 脱敏 / ⑦ 还原：全由程序完成，同一个人在所有笔录里编号一致。"""
import re

PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")


def _person_code(i: int) -> str:
    return "人员" + chr(ord("A") + i)


def mask(texts: list[str], persons: list[str]) -> tuple[list[str], dict[str, str]]:
    """把人名和手机号替换成编号。返回（脱敏后文本, 编号→原文）。"""
    mapping: dict[str, str] = {}
    name_to_code: dict[str, str] = {}
    # 长名字先替换，避免「王海」先于「王海涛」被替换掉一半
    for i, name in enumerate(sorted(persons, key=len, reverse=True)):
        code = _person_code(i)
        name_to_code[name] = code
        mapping[code] = name

    phone_to_code: dict[str, str] = {}
    out = []
    for text in texts:
        for name, code in name_to_code.items():
            text = text.replace(name, code)

        def repl(m: re.Match) -> str:
            phone = m.group(0)
            if phone not in phone_to_code:
                code = f"电话{len(phone_to_code) + 1}"
                phone_to_code[phone] = code
                mapping[code] = phone
            return phone_to_code[phone]

        out.append(PHONE_RE.sub(repl, text))
    return out, mapping


def unmask(text: str, mapping: dict[str, str]) -> str:
    # 长编号先还原，避免「电话1」吃掉「电话10」
    for code in sorted(mapping, key=len, reverse=True):
        text = text.replace(code, mapping[code])
    return text
