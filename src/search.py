"""بحث في مجموعة مستندات عربية من سطر الأوامر.

    python3 src/search.py "اين ولد ابن خلدون"
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from normalize import tokenize          # noqa: E402
from bm25 import BM25                    # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"


def load_passages() -> list[dict]:
    """كل ملف = مستند، وكل فقرة (سطر فاضي بينهم) = مقطع نبحث فيه."""
    passages = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        raw = path.read_text(encoding="utf-8")
        for n, block in enumerate(raw.split("\n\n")):
            block = block.strip()
            if block:
                passages.append({"id": f"{path.stem}#{n}", "doc": path.stem, "text": block})
    return passages


def main() -> None:
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        print('استخدم: python3 src/search.py "سؤالك هنا"')
        return
    passages = load_passages()
    index = BM25([tokenize(p["text"], stem=True) for p in passages])
    hits = index.search(tokenize(query, stem=True), k=3)
    if not hits:
        print("مفيش نتيجة. جرّب كلمات تانية.")
        return
    print(f'السؤال: {query}\n')
    for rank, (i, score) in enumerate(hits, 1):
        p = passages[i]
        print(f"{rank}. [{p['id']}]  ({score:.2f})")
        print(f"   {p['text']}\n")


if __name__ == "__main__":
    main()
