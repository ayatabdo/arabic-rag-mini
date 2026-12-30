"""BM25 — خوارزمية ترتيب نتائج البحث.

الفكرة ببساطة:
- كل كلمة في سؤال البحث ليها وزن. الكلمة النادرة وزنها أعلى من الشائعة (IDF).
- كل مقطع نصي ليه طول. المقطع الطويل بيتعاقب شوية (b).
- تكرار الكلمة في المقطع بيفيد، بس بفايدة متناقصة (k1): أول مرة بتفرق كتير،
  تاني وتالت مرة أقل.

المعادلة (BM25 القياسية):
  score = Σ IDF(q) * (f * (k1+1)) / (f + k1 * (1 - b + b * |d| / avgdl))
"""
import math
from collections import Counter


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.N = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.tfs = [Counter(d) for d in docs]
        self.df = Counter()
        for tf in self.tfs:
            for term in tf:
                self.df[term] += 1

    def idf(self, term: str) -> float:
        # صيغة BM25 المعتادة مع +0.5 عشان مايبقاش الوزن سالب
        n = self.df.get(term, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def score(self, query: list[str], i: int) -> float:
        tf = self.tfs[i]
        dl = self.doc_len[i] or 1
        s = 0.0
        for term in query:
            f = tf.get(term, 0)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
            s += self.idf(term) * (f * (self.k1 + 1)) / denom
        return s

    def search(self, query: list[str], k: int = 3) -> list[tuple[int, float]]:
        scored = [(i, self.score(query, i)) for i in range(self.N)]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]
