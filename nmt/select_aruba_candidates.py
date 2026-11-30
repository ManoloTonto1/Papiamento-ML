"""Pick diverse, clean, everyday Aruban sentences from data/mono/pap_aw.txt as test-set candidates.

Writes data/splits/aruba_sent_candidates.txt (one sentence per line) and a .meta.tsv with the
source document of each line. The sentences are NOT translated here; a person translates/verifies them.

Filters: 5-25 words; ends in . ? or !; every word seen >= 3 times in the Aruban corpus (OCR proxy);
no digits-heavy, name-heavy, quoted or bracketed text; no old pre-1976 spelling (oe, nj, j- for y-);
no religious vocabulary; no Curaçao spelling markers; at most 2 sentences per document and a
cap per source series. News from a local news site (modern, born-digital, no OCR errors) supplies --news_share of the
sentences, spread over its categories (obituaries and lottery excluded); archive.org OCR text the rest.
"""
import argparse
import collections
import html
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MONO, OUT = ROOT / "data/mono", ROOT / "data/splits/aruba_sent_candidates.txt"
TOK = re.compile(r"[^\W\d_]+")
RELIGIOUS = re.compile(r"\b(dios|señor|senor|hesus|jesus|cristo|cristian\w*|spirito|spiritu|santo|santa|oracion\w*|"
                       r"resa|iglesia\w*|misa|biblia|bendici\w*|pecado\w*|angel\w*|profeta\w*|apostel\w*|sacrament\w*|"
                       r"bijbel|gloria|alma|cielo|cielu|tata celestial|virgen|pastor\w*|sacerdote\w*|padre|"
                       r"amen|evangeli\w*|salbador|reino di)\b", re.I)
OLD_SPELLING = re.compile(r"\w+oe\b|nj|\bj[aeiou]|\bdj|\bque\b", re.I)
CW_MARK = re.compile(r"\b(ku|kon|kas|bai|i|kos|kada)\b|shon\b|[òù]|\w[áéíóú]\b", re.I)
DUTCH = re.compile(r"\b(de|het|een|van|en|voor|niet|zijn|wordt|werd|ook|bij)\b")


def ok(s, freq):
    words = s.split()
    if not 5 <= len(words) <= 25 or s[-1] not in ".?!":
        return False
    if re.search(r"[\"“”«»()\[\]/:;]|\.\.|\d{3,}|\b[A-Z]\.", s) or sum(c.isdigit() for c in s) > 4:
        return False
    toks = TOK.findall(s)
    if any(freq[t.lower()] < 3 for t in toks):
        return False
    if sum(t[0].isupper() for t in toks[1:]) > 0.2 * len(toks):
        return False
    return not (RELIGIOUS.search(s) or OLD_SPELLING.search(s) or CW_MARK.search(s) or DUTCH.search(s))


def news_categories():
    d = ROOT / "data/raw/news_24ora"
    if not (d / "posts.jsonl").exists():
        return {}
    names = {int(k): html.unescape(v["name"]) for k, v in json.loads((d / "categories.json").read_text()).items()}
    cats = {}
    for line in (d / "posts.jsonl").open(encoding="utf-8"):
        p = json.loads(line)
        c = [names.get(i, "") for i in p.get("categories", []) if names.get(i) not in ("Featured", "Video", "Uncategorized")]
        cats[f"news_24ora/{p['id']}"] = c[0] if c else "Local"
    return cats


SKIP_NEWS = {"Obituario", "Loteria"}


def series(doc, cats=None):
    if doc.startswith("news_24ora/"):
        return "24ora:" + (cats or {}).get(doc, "?")
    # archive_more/BNA-DIG-BONDIA-2015-03-02 -> BNA-DIG-BONDIA ; other items -> their collection-ish prefix
    name = doc.split("/", 1)[1]
    parts = name.split("-")
    return "-".join(parts[:3]) if name.startswith(("BNA-", "ANA-")) else parts[0][:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--per_doc", type=int, default=2)
    ap.add_argument("--per_series", type=int, default=25)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--news_share", type=float, default=0.8)
    args = ap.parse_args()

    sents = (MONO / "pap_aw.txt").read_text(encoding="utf-8").splitlines()
    docs = (MONO / "pap_aw.meta.tsv").read_text(encoding="utf-8").splitlines()
    freq = collections.Counter(t.lower() for s in sents for t in TOK.findall(s))
    pool = [(s, d) for s, d in zip(sents, docs) if ok(s, freq)]
    print(f"{len(pool)} of {len(sents)} sentences pass the filters")

    cats = news_categories()
    pool = [(s, d) for s, d in pool if not (d.startswith("news_24ora/") and cats.get(d) in SKIP_NEWS)]
    random.Random(args.seed).shuffle(pool)
    n_news = round(args.n * args.news_share) if any(d.startswith("news_24ora/") for _, d in pool) else 0
    quota = {"news": n_news, "other": args.n - n_news}
    per_doc, per_series, picked, seen_words = collections.Counter(), collections.Counter(), [], []
    taken = collections.Counter()
    for s, d in pool:
        kind = "news" if d.startswith("news_24ora/") else "other"
        ser = series(d, cats)
        cap = max(args.per_series, n_news // 6) if kind == "news" else args.per_series
        if taken[kind] >= quota[kind] or per_doc[d] >= args.per_doc or per_series[ser] >= cap:
            continue
        w = set(t.lower() for t in TOK.findall(s))
        if any(len(w & o) > 0.6 * min(len(w), len(o)) for o in seen_words):  # too similar to one already picked
            continue
        per_doc[d] += 1
        per_series[ser] += 1
        taken[kind] += 1
        seen_words.append(w)
        picked.append((s, d))
        if len(picked) == args.n:
            break
    OUT.write_text("".join(s + "\n" for s, _ in picked), encoding="utf-8")
    OUT.with_suffix(".meta.tsv").write_text("".join(d + "\n" for _, d in picked), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(picked)} sentences from {len(per_doc)} documents, {len(per_series)} series")
    print(per_series.most_common(15))


if __name__ == "__main__":
    main()
