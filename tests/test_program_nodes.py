"""程序节点的单元测试，不需要 Key。"""
from crosscheck.chunking import chunk_transcript
from crosscheck.evaluate import matches, score
from crosscheck.masking import mask, unmask
from crosscheck.verify import check_findings


def test_mask_is_consistent_across_transcripts_and_reversible():
    texts = ["被询问人：王海涛 电话 13812345678，见过王海", "王海说王海涛打了 13812345678"]
    masked, mapping = mask(texts, ["王海", "王海涛"])
    assert "王海" not in "".join(masked) and "138" not in "".join(masked)
    # 同一个人、同一个号码在两份笔录里编号一致
    code_long = next(k for k, v in mapping.items() if v == "王海涛")
    assert code_long in masked[0] and code_long in masked[1]
    assert [unmask(m, mapping) for m in masked] == texts


def test_chunk_by_qa_pairs():
    t = {"id": "T1", "text": "被询问人：人员A\n问：几点？\n答：8 点。\n问：在哪？\n答：门口。"}
    chunks = chunk_transcript(t)
    assert [c["chunk_id"] for c in chunks] == ["T1-Q1", "T1-Q2"]
    assert chunks[0]["speaker"] == "人员A" and chunks[1]["a"] == "门口。"


def test_verify_rejects_fabricated_and_accepts_whitespace_variants():
    chunks = [{"chunk_id": "T1-Q1", "transcript_id": "T1", "speaker": "人员A", "q": "几点？", "a": "大概晚上 8 点，有一个男的"},
              {"chunk_id": "T1-Q2", "transcript_id": "T1", "speaker": "人员A", "q": "在哪？", "a": "门口"}]

    def f(cid, quote):
        return {"type": "矛盾", "event": "e", "detail": "", "citations": [{"chunk_id": cid, "quote": quote}]}

    ok = f("T1-Q1", "晚上8点")
    fake = f("T1-Q1", "他喝醉了")
    wrong_chunk = f("T1-Q2", "晚上8点")  # 原文存在，但不在所引的那一问里
    bad_id = f("T9-Q1", "晚上")
    none = {"type": "缺口", "event": "e", "detail": "", "citations": []}
    r = check_findings([ok, fake, wrong_chunk, bad_id, none], chunks)
    assert r[0] == [] and all(r[1:])


def test_score():
    exp = {"expected": [{"type": "矛盾", "topic": "时间", "keywords": [["8点"], ["9点半"]]},
                        {"type": "缺口", "topic": "开柜", "keywords": [["开柜"]]}],
           "acceptable": [{"type": "缺口", "topic": "身份", "keywords": [["身份"]]}]}
    f1 = {"type": "矛盾", "event": "时间", "detail": "一说 8 点一说 9 点半", "citations": []}
    f2 = {"type": "缺口", "event": "身份不明", "detail": "", "citations": []}
    f3 = {"type": "歧义", "event": "无关", "detail": "", "citations": []}
    assert matches(f1, exp["expected"][0])
    s = score([f1, f2, f3], exp)
    assert s["found"] == 1 and s["recall"] == 0.5
    assert s["false_positives"] == 1  # f2 在 acceptable 里不算误报，f3 算


def test_one_finding_counts_for_only_one_expected():
    exp = {"expected": [{"type": "矛盾", "topic": "金额", "keywords": [["386"]]},
                        {"type": "矛盾", "topic": "红烧鱼", "keywords": [["鱼"]]}]}
    both = {"type": "矛盾", "event": "账单", "detail": "386 元里有没点的鱼", "citations": []}
    assert score([both], exp)["found"] == 1
    fish = {"type": "歧义", "event": "鱼是谁加的", "detail": "", "citations": []}
    assert score([both, fish], exp)["found"] == 2  # 最大匹配：both→金额，fish→红烧鱼
