"""② 切片：按「问 / 答」切成问答对，适配模型上下文长度。"""
import re

from .state import Chunk, Transcript

SPEAKER_RE = re.compile(r"被询问人[：:]\s*(\S+)")


def chunk_transcript(t: Transcript) -> list[Chunk]:
    m = SPEAKER_RE.search(t["text"])
    speaker = m.group(1) if m else "未知"
    chunks: list[Chunk] = []
    q = None
    for line in t["text"].splitlines():
        line = line.strip()
        if line.startswith(("问：", "问:")):
            q = line[2:].strip()
        elif line.startswith(("答：", "答:")) and q is not None:
            chunks.append(
                Chunk(
                    chunk_id=f"{t['id']}-Q{len(chunks) + 1}",
                    transcript_id=t["id"],
                    speaker=speaker,
                    q=q,
                    a=line[2:].strip(),
                )
            )
            q = None
    return chunks
