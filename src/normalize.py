"""تطبيع النص العربي + تقسيمه لكلمات.

الفكرة: العربي بيتكتب بأشكال مختلفة للكلمة الواحدة
(إبراهيم / ابراهيم / إبراهيم، مكتبة / مكتبه، مصطفى / مصطفي).
لو سبنا الكلمات زي ما هي، البحث بيفشل حتى لو المعنى واحد.
هنا بنوحّد الشكل قبل ما ندور.
"""
import re
import unicodedata

# التشكيل: الفتحة والضمة والكسرة والسكون والشدة والتنوين
DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"  # ـ التطويل

ARABIC_INDIC = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
EXTENDED_INDIC = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}

# كلمات وظيفية شائعة، مالهاش قيمة في البحث
STOPWORDS = set("""
في من على عن الى إلى مع هذا هذه ذلك تلك التي الذي الذين هو هي هم ان أن إن
كان كانت يكون تكون قد لقد ما لا لم لن كل بعض بين او أو ثم كما حتى منذ عند
وقد وكان هناك هنا كذلك ايضا أيضا لكن بل غير سوى
""".split())

PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ك", "ل")
SUFFIXES = ("ها", "هم", "هن", "كما", "كم", "نا", "ات", "ون", "ين", "ية", "ه", "ي", "ا")


def normalize(text: str, *, stem: bool = False) -> str:
    """توحيد شكل الحروف وإزالة التشكيل والعلامات."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(ARABIC_INDIC).translate(EXTENDED_INDIC)
    text = DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    # الألف بكل أشكالها -> ا
    text = re.sub("[إأآٱ]", "ا", text)
    # الألف المقصورة والياء
    text = text.replace("ى", "ي")
    # الهمزة على واو/ياء
    text = text.replace("ؤ", "و").replace("ئ", "ي").replace("ء", "")
    # التاء المربوطة -> ه (الناس بتكتبها الشكلين)
    text = text.replace("ة", "ه")
    # أي علامة ترقيم -> مسافة
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if stem:
        text = " ".join(_light_stem(w) for w in text.split())
    return text


def _light_stem(word: str) -> str:
    """تجريد بسيط: شيل «ال» والواو/الباء/الكاف/اللام من الأول،
    وشيل لواحق الجمع والضمير من الآخر. مش جذع كامل، بس بيقرّب الصيغ."""
    if len(word) <= 3:
        return word
    for p in PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3:
            word = word[len(p):]
            break
    for s in SUFFIXES:
        if word.endswith(s) and len(word) - len(s) >= 3:
            word = word[: -len(s)]
            break
    return word


def tokenize(text: str, *, stem: bool = False) -> list[str]:
    """تطبيع + تقسيم + شيل كلمات الوقف."""
    words = normalize(text, stem=stem).split()
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def tokenize_baseline(text: str) -> list[str]:
    """خط الأساس: تقسيم على المسافات من غير أي تطبيع.
    بنستخدمه في eval عشان نقيس هل التطبيع فرق فعلاً ولا لأ."""
    return [w for w in re.split(r"\s+", text.strip()) if w]
