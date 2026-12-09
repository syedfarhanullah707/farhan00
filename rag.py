"""Chunking, a small BM25 retriever, and context building."""
import math
import re
from collections import Counter
from dataclasses import dataclass


@dataclass
class Chunk:
    source: str
    idx: int
    text: str


def chunk_sources(sources, size=1200, overlap=150):
    chunks = []
    for s in sources:
        text, i, n = s.text, 0, 0
        while i < len(text):
            end = min(i + size, len(text))
            if end < len(text):  # break on a sentence/paragraph boundary if we can
                cut = max(text.rfind("\n", i, end), text.rfind(". ", i, end))
                if cut > i + size * 0.5:
                    end = cut + 1
            chunks.append(Chunk(s.name, n, text[i:end].strip()))
            n += 1
            if end >= len(text):
                break
            i = max(end - overlap, i + 1)
    return [c for c in chunks if c.text]


def tokens(t):
    return re.findall(r"[a-z0-9]+", t.lower())


class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(tokens(c.text)) for c in chunks]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 1
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + .5) / (f + .5)) for t, f in df.items()}

    def search(self, query, k=6):
        q = tokens(query)
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                f = d.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [self.chunks[i] for _, i in scored[:k]]


def format_chunks(chunks):
    return "\n\n".join(f"[Source: {c.source} #{c.idx + 1}]\n{c.text}" for c in chunks)


def overview_context(chunks, max_chars=24000):
    """Whole-notebook context; if too long, sample evenly so every part is represented."""
    total = sum(len(c.text) for c in chunks)
    if total <= max_chars:
        return format_chunks(chunks)
    keep = max(1, int(len(chunks) * max_chars / total))
    step = len(chunks) / keep
    picked = [chunks[int(i * step)] for i in range(keep)]
    return format_chunks(picked)
