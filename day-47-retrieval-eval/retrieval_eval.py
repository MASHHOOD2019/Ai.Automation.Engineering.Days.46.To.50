"""Deterministic retrieval evaluation harness for RAG pipelines.

Before tuning embeddings or prompts, measure retrieval on its own: given a
corpus and a golden set (query -> relevant doc ids), this computes
Recall@k, Precision@k and MRR for a TF-IDF cosine retriever, then gates on
thresholds so a chunking or indexing change that hurts retrieval fails CI
instead of silently degrading answers. No network, no model downloads:
the same input always produces the same numbers.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = frozenset("a an and are as at be by for in is it of on or the to with".split())


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


class TfidfIndex:
    def __init__(self, docs: dict[str, str]):
        if not docs:
            raise ValueError("corpus is empty")
        self.doc_ids = list(docs)
        doc_tokens = {d: tokens(t) for d, t in docs.items()}
        df = Counter(t for toks in doc_tokens.values() for t in set(toks))
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vectors = {d: self._vectorize(toks) for d, toks in doc_tokens.items()}

    def _vectorize(self, toks: list[str]) -> dict[str, float]:
        if not toks:
            return {}
        counts = Counter(toks)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0)
               for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int) -> list[str]:
        if k < 1:
            raise ValueError("k must be >= 1")
        qv = self._vectorize(tokens(query))
        scored = [
            (sum(w * self.vectors[d].get(t, 0.0) for t, w in qv.items()), d)
            for d in self.doc_ids
        ]
        # Score desc, doc id asc: ties break deterministically.
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [d for score, d in scored[:k] if score > 0]


@dataclass
class Metrics:
    recall_at_k: float
    precision_at_k: float
    mrr: float
    queries: int

    def summary(self, k: int) -> str:
        return (f"queries={self.queries} recall@{k}={self.recall_at_k:.3f} "
                f"precision@{k}={self.precision_at_k:.3f} mrr={self.mrr:.3f}")


def evaluate(index: TfidfIndex, golden: list[dict], k: int = 3) -> Metrics:
    if not golden:
        raise ValueError("golden set is empty")
    recalls, precisions, reciprocal_ranks = [], [], []
    for case in golden:
        relevant = set(case["relevant"])
        if not relevant:
            raise ValueError(f"query has no relevant docs: {case['query']!r}")
        unknown = relevant - set(index.doc_ids)
        if unknown:
            raise ValueError(f"golden set references unknown docs: {sorted(unknown)}")
        hits = index.search(case["query"], k)
        found = [h for h in hits if h in relevant]
        recalls.append(len(found) / len(relevant))
        precisions.append(len(found) / k)
        rr = 0.0
        for rank, hit in enumerate(hits, start=1):
            if hit in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)
    n = len(golden)
    return Metrics(sum(recalls) / n, sum(precisions) / n,
                   sum(reciprocal_ranks) / n, n)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: retrieval_eval.py <corpus.json> <golden.json>",
              file=sys.stderr)
        return 2
    corpus = json.loads(Path(argv[1]).read_text())
    golden = json.loads(Path(argv[2]).read_text())
    metrics = evaluate(TfidfIndex(corpus), golden, k=3)
    print(metrics.summary(3))
    # Quality gate: fail loudly rather than ship worse retrieval.
    if metrics.recall_at_k < 0.8 or metrics.mrr < 0.6:
        print("GATE FAILED: retrieval below threshold", file=sys.stderr)
        return 1
    print("gate: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
