"""Clean the archive.org OCR text into monolingual Papiamento sentences, split by spelling system.

Input:  data/raw/news_24ora/posts.jsonl (24ora.com news), data/raw/gobierno_aw/pages.jsonl (Papiamento side),
        data/raw/papwiki/articles.jsonl (pap.wikipedia, CC BY-SA, from nmt/extract_papwiki.py),
        data/raw/storyweaver/archive_text/*.txt (StoryWeaver Aruban children's books, CC BY 4.0, OCR from archive.org;
        attribution from data/raw/storyweaver/books.jsonl),
        data/raw/archive_aruba/*.txt and data/raw/archive_more/*.txt (archive.org `_djvu.txt` OCR).
Output: data/mono/pap_aw.txt (Aruban spelling), data/mono/pap_cw.txt (Curaçao/Bonaire spelling),
        one sentence per line, plus data/mono/stats.json and data/mono/pap_aw.meta.tsv / pap_cw.meta.tsv
        (source document of every kept sentence, same line order), and data/mono/docs_{aw,cw,mixed}.jsonl:
        whole cleaned documents (clean Papiamento paragraphs, deduplicated, held-out removed) with
        source/date/url/title/category metadata, for LLM continued pretraining.

Steps (each counted in stats.json):
 1. OCR repair (archive text) / boilerplate removal (news: "Pa mas lesa TREMPAN", photo credits, share text): join words hyphenated across line breaks, merge wrapped lines into paragraphs,
    drop page numbers, running headers (lines repeated many times in a document) and junk lines.
 2. Sentence split (punctuation + capital, with abbreviation protection).
 3. Quality filter: 4-60 words, ends in . ! ? or …, Latin letters only, few broken tokens, not all caps.
 4. Language ID with GlotLID (models/glotlid/model.bin): keep pap_Latn with p >= 0.5.
 5. Orthography: count Aruban markers (c before a/o/u, -cion, qu, conjunction y, bay/hay...) against
    Curaçao markers (k before a/o/u, -shon, conjunction i, bai, final stressed accents, ò/ù).
    Sentence label wins when it has markers; unmarked sentences inherit the document label.
 6. Deduplicate exactly (normalised text) and near-exactly (letters-only key + MinHash LSH on char 5-grams).
 7. Drop sentences overlapping a held-out set (dev, test, flores_*, aruba_sent_test): same normalised
    text, or a shared 8-word sequence with any held-out sentence.

Usage: python nmt/clean_mono.py [--sources news_24ora gobierno_aw archive_aruba archive_more] [--no-minhash]
"""
import argparse
import collections
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, SPLITS, OUT = ROOT / "data/raw", ROOT / "data/splits", ROOT / "data/mono"
GLOTLID = ROOT / "models/glotlid/model.bin"
HELD_OUT = ["dev", "test", "flores_dev", "flores_devtest", "aruba_sent_test"]

# ---------------------------------------------------------------- OCR repair
SOFT_HYPHEN_END = re.compile(r"(\w)[-¬­‐‑]\s*$")
PAGE_NUM = re.compile(r"^[\W_]*(?:pag(?:ina)?\.?|p\.|blz\.?|page)?\s*[-–—]?\s*\d{1,4}\s*[-–—]?[\W_]*$", re.I)
SENT_END = re.compile(r"[.!?:;\"'”»)]\s*$")
LETTER = re.compile(r"[^\W\d_]")


def junk_line(line):
    s = line.strip()
    if not s:
        return False
    if PAGE_NUM.match(s):
        return True
    letters = len(LETTER.findall(s))
    if letters < 2 or letters < 0.5 * len(s.replace(" ", "")):
        return True
    words = s.split()
    if len(words) >= 3 and sum(len(w) == 1 for w in words) > 0.6 * len(words):  # "C ^ D l i"
        return True
    return False


def paragraphs(text):
    """Turn djvu OCR text into a list of paragraph strings."""
    text = unicodedata.normalize("NFC", text).replace("­", "-").replace("\f", "\n\n\n")
    lines = [l.rstrip() for l in text.split("\n")]
    nonblank = [l.strip() for l in lines if l.strip()]
    # running headers/footers: short lines repeated on many pages
    counts = collections.Counter(nonblank)
    repeated = {l for l, c in counts.items() if c >= 4 and len(l) < 80 and len(nonblank) > 100}
    # some OCR puts a blank line after every line; then single blank lines are not paragraph breaks
    n_followed_by_blank = sum(1 for a, b in zip(lines, lines[1:]) if a.strip() and not b.strip())
    soft_blank = len(nonblank) > 20 and n_followed_by_blank > 0.8 * len(nonblank)

    paras, cur, blanks = [], [], 0

    def flush():
        if cur:
            paras.append(" ".join(cur))
            cur.clear()

    for raw in lines:
        s = raw.strip()
        if not s:
            blanks += 1
            continue
        if s in repeated or junk_line(s):
            blanks += 1
            continue
        if cur:
            prev = cur[-1]
            hyphen = SOFT_HYPHEN_END.search(prev)
            if hyphen and s[0].islower():  # "Bestuurscol-" + "lege" -> "Bestuurscollege"
                cur[-1] = prev[: hyphen.start(1) + 1] + s.split(" ", 1)[0]
                rest = s.split(" ", 1)[1] if " " in s else ""
                if rest:
                    cur[-1] += " " + rest
                blanks = 0
                continue
            brk = blanks >= (2 if soft_blank else 1)
            if soft_blank and blanks == 1 and SENT_END.search(prev) and s[0].isupper():
                brk = True
            if not brk and len(prev) < 35 and not SENT_END.search(prev) and s[:1].isupper() and prev.isupper():
                brk = True  # all-caps headline followed by text
            if brk:
                flush()
        cur.append(s)
        blanks = 0
    flush()
    return paras


# ---------------------------------------------------------------- sentence split
ABBREV = {"sr", "sra", "srta", "dr", "drs", "mr", "mrs", "ms", "st", "sto", "sta", "no", "nr", "nos", "pag", "blz",
          "ing", "prof", "mgr", "ir", "lic", "jr", "sn", "etc", "vs", "art", "fig", "tel", "ca", "c", "ej", "p", "pa",
          "dhr", "mevr", "bv", "o.a", "a.b.v", "f", "afl", "cap", "vol", "ed", "min", "max", "aprox", "dept", "gen"}
SPLIT = re.compile(r"(?<=[.!?…])[\"'”»)]*\s+(?=[\"'“«(]?[A-ZÁÉÍÓÚÑÜÈÒÙ0-9])")


def sentences(para):
    para = re.sub(r"\s+", " ", para).strip()
    out, start = [], 0
    for m in SPLIT.finditer(para):
        chunk = para[start:m.start()].rstrip()
        last = chunk.split(" ")[-1].rstrip(".!?…").lower() if chunk else ""
        if chunk.endswith(".") and (last in ABBREV or (len(last) == 1 and last.isalpha())):
            continue
        out.append(para[start:m.end()].strip())
        start = m.end()
    out.append(para[start:].strip())
    return [s for s in out if s]


# ---------------------------------------------------------------- quality filter
WORDLIKE = re.compile(r"^[\"'“”‘’«»(\[¿¡-]*[^\W\d_]+(?:['’-][^\W\d_]+)*[.,;:!?\"'“”‘’»)\]…-]*$")
NUMLIKE = re.compile(r"^[\"'(]*[\d.,:/%-]+[.,;:)\"']*$")
END_PUNCT = re.compile(r"[.!?…][\"'”’»)]*$")
BAD_CHARS = re.compile(r"[\^§¬|{}<>\\@#*_=~`£€¥©®™•■□▪◆●¤°]")


def quality(s):
    words = s.split()
    if not 4 <= len(words) <= 60:
        return "length"
    if BAD_CHARS.search(s):
        return "bad_chars"
    good = sum(1 for w in words if WORDLIKE.match(w) or NUMLIKE.match(w))
    if good < 0.85 * len(words):
        return "ocr_tokens"
    if sum(len(w.strip(".,;:!?\"'()")) == 1 for w in words) > 0.3 * len(words):
        return "ocr_tokens"
    if not END_PUNCT.search(s):
        return "no_end_punct"  # headings, captions and text cut off by a column or page break
    letters = LETTER.findall(s)
    if any(not unicodedata.name(c, "").startswith("LATIN") for c in letters):
        return "non_latin"
    if len(letters) < 0.7 * len(s.replace(" ", "")):
        return "not_letters"
    if sum(c.isupper() for c in letters) > 0.4 * len(letters):
        return "caps"
    if not s[0].isupper() and not s[0] in "\"'“«(¿¡0123456789":
        return "fragment_start"
    return None


# ---------------------------------------------------------------- orthography
TOK = re.compile(r"[^\W\d_]+", re.U)
AW_WORDS = {"y", "bay", "hay", "cu", "con", "cas", "cos", "caminda", "cada", "como", "contra", "cuater", "cumpli", "cosa"}
CW_WORDS = {"i", "bai", "hai", "ku", "kon", "kas", "kos", "kaminda", "kada", "komo", "kontra", "kuater", "kumpli", "kosa"}
# words with c/k in Papiamento that both systems share or that are proper names are ignored by requiring
# the c/k word not to be capitalised (names like Curaçao, Karel)


def ortho_counts(s):
    aw = cw = 0
    for t in TOK.findall(s):
        lo = t.lower()
        if lo in AW_WORDS:
            aw += 1
            continue
        if lo in CW_WORDS:
            cw += 1
            continue
        if t[0].isupper():
            continue  # likely a name (Curaçao, Karel)
        if re.search(r"c[aou]|qu|cion$|cionnan$|ce$|ci$", lo) and "k" not in lo:
            aw += 1
        elif re.search(r"k[aou]|shon$|shonnan$", lo) and "c" not in lo:
            cw += 1
        elif re.search(r"[áéíóú]$|[òù]", lo):
            cw += 1
    return aw, cw


def label(aw, cw, margin=1.5):
    if aw == cw == 0:
        return "unk"
    if aw >= margin * cw and aw > cw:
        return "aw"
    if cw >= margin * aw and cw > aw:
        return "cw"
    return "mixed"


# ---------------------------------------------------------------- dedup + held-out
def norm(s):
    return " ".join(s.lower().split())


def letters_key(s):
    return "".join(c for c in s.lower() if c.isalpha())


def held_out_keys():
    exact, grams = set(), set()
    for split in HELD_OUT:
        p = SPLITS / f"{split}.tsv"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            for side in line.split("\t"):
                exact.add(norm(side))
                exact.add(letters_key(side))
                w = TOK.findall(side.lower())
                grams |= {" ".join(w[i:i + 8]) for i in range(len(w) - 7)}
    exact.discard("")
    return exact, grams


def overlaps_held_out(s, exact, grams):
    if norm(s) in exact or letters_key(s) in exact:
        return True
    w = TOK.findall(s.lower())
    return any(" ".join(w[i:i + 8]) in grams for i in range(len(w) - 7))


# ---------------------------------------------------------------- main
class Stats:
    def __init__(self):
        self.steps = collections.OrderedDict()

    def add(self, step, key, n_sent, n_words):
        d = self.steps.setdefault(step, collections.defaultdict(lambda: [0, 0]))
        d[key][0] += n_sent
        d[key][1] += n_words

    def as_dict(self):
        return {step: {k: {"sentences": v[0], "words": v[1]} for k, v in sorted(d.items())}
                for step, d in self.steps.items()}


NEWS_BOILERPLATE = re.compile(
    r"^(pa (mas|un relato mas amplio|e relato mas amplio|mas informacion),? ?lesa|lesa (mas|tambe|aki)|mira (e )?video|"
    r"foto|fotonan|potret|potretnan|fuente|source|credit|click|klik|share|comparti|sigui nos|follow us|advertentie|"
    r"anuncio|sponsored|tags?:|categor)\b|trempan\.com|https?://|www\.|@\w|\b(facebook|instagram|whatsapp|twitter)\b",
    re.I)


def news_paragraphs(text):
    out = []
    for line in text.split("\n"):
        line = " ".join(line.split())
        if not line or NEWS_BOILERPLATE.search(line) and len(line.split()) < 25:
            continue
        out.append(line)
    return out


DOMAIN_COLLECTIONS = [
    ("news", {"arubanewspapers", "aruba-documentation", "thenewsaruba"}),
    ("education", {"educationaruba", "mana-education"}),
    ("government", {"arubagovernment", "eilandsraad", "aruba-koninklijkhuis"}),
    ("culture", {"bnapapiamento", "cultura.aw", "monumentsfundaruba", "monumentenbureau", "aruba-revista", "aruba-posters",
                 "lagocollection", "arubiana", "musicaruba", "aruba-carnaval", "18dimaart", "archivo-nacional-aruba",
                 "antilliana", "caribiana", "festivaldibuki", "stichtingrancho", "sclavitud", "aruba-guera", "bnakostbare"}),
]
RELIGION = re.compile(r"religi|biblia|bijbel|bible|catecism|catequesis|evangeli|testament|iglesia|kerk|church|oracion|"
                      r"misa\b|novena|rosario|devocion|christian|cristian|tract", re.I)
EDUCATION_ID = re.compile(r"STORYWEAVER|SKOLIKOMUNIDAT|gramatica|ortografia|morfologia|palabra|dictionar|vocabular|"
                          r"leesboek|lesboek|buki-di-les|enseñansa|ensenansa|scol|school|curso|aspecto-verbal", re.I)
GOVERNMENT_ID = re.compile(r"EILANDSRAAD|GOBIERNO|VOORLICHTING|ELECCION|STATEN|PARLAMENTO|LANDSVERORDENING", re.I)


def domain_of(source, ident, collections_=(), title=""):
    """government / culture / education / news / religion / other, for the search index."""
    if source == "gobierno_aw":
        return "government"
    if source == "news_24ora":
        return "news"
    cols = set(collections_ or [])
    if RELIGION.search(f"{title or ''} {ident} {' '.join(cols)}"):
        return "religion"
    for dom, names in DOMAIN_COLLECTIONS:
        if cols & names and dom == "news":
            return dom
    if source == "archive_aruba" or cols & DOMAIN_COLLECTIONS[1][1] or EDUCATION_ID.search(f"{ident} {title or ''}"):
        return "education"
    if cols & DOMAIN_COLLECTIONS[2][1] or GOVERNMENT_ID.search(ident):
        return "government"
    if cols & DOMAIN_COLLECTIONS[3][1]:
        return "culture"
    return "other"


def archive_metadata():
    mdf = RAW / "archive_more/_metadata.json"
    return {x["identifier"]: x for x in json.loads(mdf.read_text(encoding="utf-8"))} if mdf.exists() else {}


def load_documents(sources):
    """Yield (doc_id, meta, paragraphs, raw_word_count) for every document of the requested sources."""
    for src in sources:
        d = RAW / src
        if src == "news_24ora":
            cats = json.loads((d / "categories.json").read_text(encoding="utf-8"))
            cat_name = {int(k): unicodedata.normalize("NFC", __import__("html").unescape(v["name"])) for k, v in cats.items()}
            for line in (d / "posts.jsonl").open(encoding="utf-8"):
                post = json.loads(line)
                paras = ([post["title"]] if post.get("title") else []) + news_paragraphs(post.get("text", ""))
                meta = {"source": src, "domain": "news", "id": post["id"], "date": post.get("date"), "url": post.get("link"),
                        "title": post.get("title"), "categories": [cat_name.get(c, str(c)) for c in post.get("categories", [])]}
                yield f"{src}/{post['id']}", meta, paras, len(post.get("text", "").split())
        elif src == "papwiki":
            for line in (d / "articles.jsonl").open(encoding="utf-8"):
                a = json.loads(line)
                paras = [a["title"]] + a["text"].split("\n")
                meta = {"source": src, "domain": "education", "id": a["id"], "url": a["url"], "title": a["title"],
                        "date": (a.get("revision_timestamp") or "")[:10] or None, "categories": [],
                        "licence": "CC BY-SA 4.0 (attribution: article URL and its history)"}
                yield f"{src}/{a['id']}", meta, paras, len(a["text"].split())
        elif src == "storyweaver":
            books = {}
            if (d / "books.jsonl").exists():
                books = {str(b["id"]): b for b in map(json.loads, (d / "books.jsonl").open(encoding="utf-8"))}
            for f in sorted((d / "archive_text").glob("BNA-DIG-STORYWEAVER-*.txt")):
                book_id = f.stem.rsplit("-", 1)[-1]
                b = books.get(book_id, {})
                text = f.read_text(encoding="utf-8", errors="replace")
                meta = {"source": src, "domain": "education", "id": book_id,
                        "url": b.get("url") or f"https://archive.org/details/{f.stem}", "title": b.get("title"),
                        "date": b.get("published"), "categories": ["children's book", f"level {b.get('level')}"],
                        "licence": "CC BY 4.0", "translator": b.get("authors_or_translators"),
                        "illustrators": b.get("illustrators"), "publisher": b.get("publisher"),
                        "original": b.get("original"), "archive_org": f"https://archive.org/details/{f.stem}"}
                yield f"{src}/{book_id}", meta, paragraphs(text), len(text.split())
        elif src == "gobierno_aw":
            for line in (d / "pages.jsonl").open(encoding="utf-8"):
                page = json.loads(line)
                paras = [" ".join(b.split()) for b in page["pap_blocks"]]
                site = "https://www.gobierno.aw"
                meta = {"source": src, "domain": "government", "id": page["pap_url"], "url": site + page["pap_url"],
                        "title": (page.get("pap_title") or "").replace(" | Gobierno di Aruba", ""), "date": None,
                        "categories": [], "breadcrumb": page.get("pap_breadcrumb") or [],
                        "url_nl": site + page["nl_url"] if page.get("nl_url") else None,
                        "url_en": site + page["en_url"] if page.get("en_url") else None}
                yield f"{src}{page['pap_url']}", meta, paras, sum(len(b.split()) for b in paras)
        else:  # archive.org OCR text files
            md = archive_metadata()
            for f in sorted(d.glob("*.txt")):
                if f.name.startswith("_"):
                    continue
                text = f.read_text(encoding="utf-8", errors="replace")
                m = md.get(f.stem, {})
                year = m.get("year") or (re.search(r"(1[89]\d\d|20\d\d)", f.stem) or [None])[0]
                cols = m.get("collection", [])
                cols = cols if isinstance(cols, list) else [cols]
                title = m.get("title")
                title = title[0] if isinstance(title, list) else title
                meta = {"source": src, "domain": domain_of(src, f.stem, cols, title), "id": f.stem,
                        "url": f"https://archive.org/details/{f.stem}", "title": title,
                        "date": str(m.get("date") or year or "")[:10] or None, "categories": cols,
                        "licence": m.get("licenseurl")}
                yield f"{src}/{f.stem}", meta, paragraphs(text), len(text.split())


def para_ok(p):
    """Light filter for document-level text: not OCR garbage, Latin letters only."""
    words = p.split()
    if not words or BAD_CHARS.search(p):
        return False
    letters = LETTER.findall(p)
    if any(not unicodedata.name(c, "").startswith("LATIN") for c in letters):
        return False
    good = sum(1 for w in words if WORDLIKE.match(w) or NUMLIKE.match(w))
    return good >= 0.85 * len(words) and len(letters) >= 0.6 * len(p.replace(" ", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["news_24ora", "gobierno_aw", "papwiki", "storyweaver", "archive_aruba", "archive_more", "archive_news"])
    ap.add_argument("--no-minhash", action="store_true")
    ap.add_argument("--out", default=None, help="output directory, default data/mono (use a scratch dir for test runs)")
    ap.add_argument("--lid-threshold", type=float, default=0.5)
    args = ap.parse_args()
    global OUT
    OUT = Path(args.out) if args.out else ROOT / "data/mono"
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [s for s in args.sources if (RAW / s).exists()]

    import fasttext
    lid = fasttext.load_model(str(GLOTLID))

    def is_pap(texts):
        if not texts:
            return []
        labels, probs = lid.f.multilinePredict(texts, 1, 0.0, "replace")
        return [(ls[0].replace("__label__", ""), ps[0]) for ls, ps in zip(labels, probs)]

    stats = Stats()
    rejects, lid_drops, doc_labels = collections.Counter(), collections.Counter(), {}
    kept = []  # (sentence, final label, doc id)
    docs_out = []  # (label, meta, paragraphs)
    exact, grams = held_out_keys()
    seen_paras = set()
    docs_dropped = collections.defaultdict(collections.Counter)  # source -> reason -> documents
    para_words = collections.defaultdict(collections.Counter)  # source -> paragraph language -> words

    for n, (doc, meta, paras, raw_words) in enumerate(load_documents(sources), 1):
        src = meta["source"]
        sents = [s for p in paras for s in sentences(p)]
        dl = label(*map(sum, zip(*[ortho_counts(s) for s in sents]))) if sents else "unk"
        doc_labels[doc] = dl
        stats.add("0_raw", dl, 0, raw_words)
        stats.add("1_ocr_fixed_split", dl, len(sents), sum(len(s.split()) for s in sents))

        # document-level text (for LLM continued pretraining): paragraphs that are clean, Papiamento, new, not held out
        cand = [p for p in paras if para_ok(p)]
        para_words[src]["ocr_garbage"] += sum(len(p.split()) for p in paras) - sum(len(p.split()) for p in cand)
        doc_paras = []
        n_dup = n_lang = 0
        whole_page = src == "gobierno_aw"  # keep government pages whole for search: drop only clear Dutch/English blocks
        for p, (lab, prob) in zip(cand, is_pap(cand)):
            key = letters_key(p)
            nw = len(p.split())
            para_words[src][lab if lab in ("pap_Latn", "nld_Latn", "eng_Latn", "spa_Latn") else "other_lang"] += nw
            if overlaps_held_out(p, exact, grams):
                continue
            if whole_page:
                if lab in ("nld_Latn", "eng_Latn", "spa_Latn") and prob >= 0.9 and nw >= 4:
                    n_lang += nw
                    continue
                doc_paras.append(p)
                continue
            if lab != "pap_Latn" or prob < args.lid_threshold:
                n_lang += nw
                continue
            if len(key) > 40 and key in seen_paras:
                n_dup += nw
                continue
            seen_paras.add(key)
            doc_paras.append(p)
        kept_words = sum(len(p.split()) for p in doc_paras)
        if kept_words >= (10 if whole_page else 30):
            # government pages are Aruban by origin; unmarked/mixed pages still go to docs_aw for search
            docs_out.append(("aw" if whole_page and dl in ("unk", "mixed") else dl, meta, doc_paras))
        else:  # why the document was dropped: its largest loss
            if not paras or not any(p.split() for p in paras):
                why = "empty"
            elif not cand:
                why = "ocr_garbage"
            elif n_lang >= max(n_dup, kept_words):
                why = "not_papiamento"
            elif n_dup > kept_words:
                why = "duplicate_paragraphs"
            else:
                why = "too_short"
            docs_dropped[src][why] += 1

        good = []
        for s in sents:
            r = quality(s)
            if r:
                rejects[r] += 1
            else:
                good.append(s)
        stats.add("2_quality", dl, len(good), sum(len(s.split()) for s in good))
        pap = []
        for s, (lab, prob) in zip(good, is_pap(good)):
            if lab == "pap_Latn" and prob >= args.lid_threshold:
                pap.append(s)
            else:
                lid_drops[lab if lab in ("nld_Latn", "eng_Latn", "spa_Latn", "pap_Latn") else "other"] += 1
        stats.add("3_langid_pap", dl, len(pap), sum(len(s.split()) for s in pap))
        for s in pap:
            sl = label(*ortho_counts(s))
            final = sl if sl in ("aw", "cw") else (dl if dl in ("aw", "cw") and sl == "unk" else "mixed")
            stats.add("4_sentence_orthography", final, 1, len(s.split()))
            kept.append((s, final, doc))
        if n % 2000 == 0:
            print(f"[{n}] {len(kept)} sentences", flush=True)

    # dedup (sources earlier in --sources win)
    seen_norm, seen_letters, deduped = set(), set(), []
    for s, l, d in kept:
        k1, k2 = norm(re.sub(r"[^\w\s]", "", s)), letters_key(s)
        if k1 in seen_norm or k2 in seen_letters:
            continue
        seen_norm.add(k1)
        seen_letters.add(k2)
        deduped.append((s, l, d))
    for s, l, _ in deduped:
        stats.add("5a_dedup_exact", l, 1, len(s.split()))
    if not args.no_minhash:
        deduped = minhash_dedup(deduped)
    for s, l, _ in deduped:
        stats.add("5b_dedup_near", l, 1, len(s.split()))

    final = [(s, l, d) for s, l, d in deduped if not overlaps_held_out(s, exact, grams)]
    for s, l, _ in final:
        stats.add("6_heldout_removed", l, 1, len(s.split()))

    for lab in ("aw", "cw"):
        rows = [(s, d) for s, l, d in final if l == lab]
        (OUT / f"pap_{lab}.txt").write_text("".join(s + "\n" for s, _ in rows), encoding="utf-8")
        (OUT / f"pap_{lab}.meta.tsv").write_text("".join(d + "\n" for _, d in rows), encoding="utf-8")
    (OUT / "pap_mixed.txt").write_text("".join(s + "\n" for s, l, _ in final if l == "mixed"), encoding="utf-8")

    doc_stats, dom_stats = collections.defaultdict(lambda: [0, 0]), collections.Counter()
    for lab, fname in (("aw", "docs_aw.jsonl"), ("cw", "docs_cw.jsonl"), (None, "docs_mixed.jsonl")):
        with (OUT / fname).open("w", encoding="utf-8") as f:
            for dl, meta, ps in docs_out:
                if (dl == lab) if lab else dl not in ("aw", "cw"):
                    f.write(json.dumps({**meta, "orthography": dl, "text": "\n".join(ps)}, ensure_ascii=False) + "\n")
                    doc_stats[fname][0] += 1
                    doc_stats[fname][1] += sum(len(p.split()) for p in ps)
                    dom_stats[f"{fname}:{meta['domain']}"] += 1

    by_src = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for s, l, d in final:
        by_src[d.split("/")[0]][l][0] += 1
        by_src[d.split("/")[0]][l][1] += len(s.split())
    out = {
        "sources": sources,
        "documents": len(doc_labels),
        "document_orthography": dict(collections.Counter(doc_labels.values())),
        "document_orthography_by_source": {src: dict(collections.Counter(v for k, v in doc_labels.items() if k.split("/")[0] == src)) for src in sources},
        "steps": stats.as_dict(),
        "quality_rejects": dict(rejects),
        "langid_drops_by_top_label": dict(lid_drops),
        "held_out_removed": len(deduped) - len(final),
        "final_by_source": {src: {l: {"sentences": v[0], "words": v[1]} for l, v in d.items()} for src, d in by_src.items()},
        "docs_files": {k: {"docs": v[0], "words": v[1]} for k, v in doc_stats.items()},
        "docs_by_domain": dict(sorted(dom_stats.items())),
        "documents_by_source": dict(collections.Counter(k.split("/")[0] for k in doc_labels)),
        "docs_written_by_source": dict(collections.Counter(m["source"] for _, m, _ in docs_out)),
        "docs_dropped_by_source": {k: dict(v) for k, v in docs_dropped.items()},
        "paragraph_words_by_language": {k: dict(v) for k, v in para_words.items()},
    }
    (OUT / "stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("steps", "final_by_source", "docs_files", "docs_by_domain")}, indent=1))


def minhash_dedup(rows, threshold=0.8, num_perm=64):
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    out = []
    for i, (s, l, d) in enumerate(rows):
        t = " ".join(TOK.findall(s.lower()))
        shingles = {t[j:j + 5] for j in range(max(1, len(t) - 4))}
        m = MinHash(num_perm=num_perm)
        m.update_batch([x.encode() for x in shingles])
        if lsh.query(m):
            continue
        lsh.insert(str(i), m)
        out.append((s, l, d))
    return out


if __name__ == "__main__":
    main()
