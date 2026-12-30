"""قياس: هل البحث شغال فعلاً؟

بنشغّل نفس الأسئلة مرتين:
  A) من غير تطبيع (خط الأساس)
  B) مع التطبيع والتجريد
وبنقارن. المقاييس:
  Recall@1 / Recall@3 : هل المقطع الصح جه في أول نتيجة / في أول ٣؟
  MRR                 : متوسط (1 / ترتيب أول نتيجة صح)

الملف اللي فيه الأسئلة: data/questions.tsv  (سؤال <tab> id المقطع الصح)
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from normalize import tokenize, tokenize_baseline   # noqa: E402
from bm25 import BM25                                # noqa: E402
from search import load_passages                     # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "data" / "questions.tsv"


def run(use_normalization: bool) -> dict:
    passages = load_passages()
    if use_normalization:
        docs = [tokenize(p["text"], stem=True) for p in passages]
    else:
        docs = [tokenize_baseline(p["text"]) for p in passages]
    index = BM25(docs)

    rows = []
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        question, gold = [c.strip() for c in line.split("\t")[:2]]
        q = tokenize(question, stem=True) if use_normalization else tokenize_baseline(question)
        ranked = [passages[i]["id"] for i, _ in index.search(q, k=3)]
        rank = ranked.index(gold) + 1 if gold in ranked else 0
        rows.append({"q": question, "gold": gold, "rank": rank, "top": ranked[:1]})

    n = len(rows)
    return {
        "rows": rows,
        "recall1": sum(1 for r in rows if r["rank"] == 1) / n,
        "recall3": sum(1 for r in rows if 1 <= r["rank"] <= 3) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
    }


def main() -> None:
    base = run(False)
    norm = run(True)
    print(f"{'':<28}{'Recall@1':>10}{'Recall@3':>10}{'MRR':>8}")
    print(f"{'بدون تطبيع':<28}{base['recall1']:>10.2f}{base['recall3']:>10.2f}{base['mrr']:>8.2f}")
    print(f"{'مع التطبيع':<28}{norm['recall1']:>10.2f}{norm['recall3']:>10.2f}{norm['mrr']:>8.2f}")
    print("\nتفاصيل (مع التطبيع):")
    for r in norm["rows"]:
        mark = "✓" if r["rank"] == 1 else ("~" if r["rank"] else "✗")
        print(f"  {mark} رتبة {r['rank'] or '-'}  {r['q']}")


if __name__ == "__main__":
    main()
