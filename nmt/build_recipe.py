"""Build the "dataset recipe" in hf/dataset-recipe/data/: pointers to every corpus we used, without the text.

Writes (all TSV with a header row):
  nllb_mined_index.tsv  the 200k filtered mined pairs (data/processed/stage1.tsv) as row numbers in
                        allenai/nllb eng_Latn-pap_Latn (0-based line of eng_Latn-pap_Latn.gz, = the HF row id) and in
                        OPUS NLLB v1 en-pap (0-based line), with the LASER score, our dual cross-entropy score
                        (nmt/score_pairs.py, lower = better) and a SHA-1 of "eng<TAB>pap" to verify rehydration
  news_urls.tsv         news posts from a local news site: post id, URL, date, the site's category names, our topic label. No titles, no text
  archive_ids.tsv       archive.org identifiers we downloaded OCR text for, with collection, year, licence URL and
                        whether/how the cleaned text entered data/mono (domain, orthography)
  gov_url_pairs.tsv     gobierno.aw Papiamento pages with their English / Dutch twin URLs and the number of sentence
                        pairs our aligner kept per page (nmt/align_gobierno.py)

Usage:
  python nmt/build_recipe.py --nllb_gz <path to allenai eng_Latn-pap_Latn.gz>   # all files
  python nmt/build_recipe.py --skip_nllb                                         # everything except the NLLB index
"""
import argparse
import csv
import gzip
import hashlib
import html
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "hf" / "dataset-recipe" / "data"
sys.path.insert(0, str(ROOT / "nmt"))


def pair_hash(e, p):
    return hashlib.sha1(f"{e}\t{p}".encode("utf-8")).hexdigest()


def write_tsv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        w.writerow(header)
        w.writerows(rows)
    print(f"{path.relative_to(ROOT)}: {len(rows)} rows")


def nllb_index(gz_path):
    stage1 = [l.rstrip("\n").split("\t") for l in open(ROOT / "data/processed/stage1.tsv", encoding="utf-8")]
    want = {(e, p): i for i, (e, p) in enumerate(stage1)}
    ours = {}
    for l in open(ROOT / "data/processed/stage1.tsv.scores", encoding="utf-8"):
        s, e, p = l.rstrip("\n").split("\t", 2)
        if (e, p) in want:
            ours[(e, p)] = s
    allenai, laser = {}, {}
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f):
            cols = line.rstrip("\n").split("\t")
            key = (cols[0].strip(), cols[1].strip())
            if key in want and key not in allenai:
                allenai[key], laser[key] = n, cols[2]
            if n % 2_000_000 == 0:
                print(f"  allenai line {n:,}: matched {len(allenai):,}", flush=True)
    opus = {}
    raw = ROOT / "data/raw/opus/NLLB"
    with open(raw / "NLLB.en-pap.en", encoding="utf-8") as fe, open(raw / "NLLB.en-pap.pap", encoding="utf-8") as fp:
        for n, (e, p) in enumerate(zip(fe, fp)):
            key = (e.strip(), p.strip())
            if key in want and key not in opus:
                opus[key] = n
    rows = []
    for (e, p), i in sorted(want.items(), key=lambda kv: kv[1]):
        rows.append([i, allenai.get((e, p), ""), opus.get((e, p), ""), laser.get((e, p), ""), ours.get((e, p), ""), pair_hash(e, p)])
    write_tsv(OUT / "nllb_mined_index.tsv", ["rank", "allenai_row", "opus_line", "laser_score", "dual_xent_score", "sha1"], rows)
    print(f"  matched allenai {len(allenai):,} / {len(want):,}; OPUS {len(opus):,} / {len(want):,}")


def news_urls():
    from train_classifier import DROP, MERGE, build_labels, load_posts
    news = ROOT / "data/raw/news_24ora"
    posts = load_posts(news)
    _, _, _, labelled = build_labels(posts, 12, 150)
    label = {p["id"]: p["label"] for p in labelled}
    cats = {int(k): html.unescape(v["name"]) for k, v in json.loads((news / "categories.json").read_text()).items()}
    rows = [[p["id"], p["link"], p["date"], "|".join(cats.get(c, str(c)) for c in p["categories"]), label.get(p["id"], "")]
            for p in sorted(posts, key=lambda p: p["date"])]
    write_tsv(OUT / "news_urls.tsv", ["post_id", "url", "date", "categories_site", "topic_label"], rows)
    print(f"  topic label rule: drop {sorted(DROP)}, merge {MERGE}, rarest kept label wins, Local only as fallback")


def archive_ids():
    meta = {m["identifier"]: m for m in json.load(open(ROOT / "data/raw/archive_more/_metadata.json", encoding="utf-8"))}
    used = {}
    for o in ("aw", "cw", "mixed"):
        path = ROOT / f"data/mono/docs_{o}.jsonl"
        if path.exists():
            for l in open(path, encoding="utf-8"):
                d = json.loads(l)
                if d["source"].startswith("archive"):
                    used[d["url"].rsplit("/", 1)[-1]] = (d["domain"], d["orthography"])
    rows = []
    for src in ("archive_aruba", "archive_more"):
        for t in sorted((ROOT / "data/raw" / src).glob("*.txt")):
            ident = t.stem
            if ident.startswith("_"):
                continue
            m = meta.get(ident, {})
            dom, ortho = used.get(ident, ("", ""))
            rows.append([ident, f"https://archive.org/details/{ident}", src, "|".join(m.get("collection", []) or []),
                         m.get("year", ""), m.get("licenseurl", ""), "yes" if ident in used else "no", dom, ortho])
    write_tsv(OUT / "archive_ids.tsv", ["identifier", "url", "batch", "collections", "year", "licenseurl", "in_corpus",
                                        "domain", "orthography"], rows)


def gov_url_pairs():
    base = "https://www.gobierno.aw"
    counts = {}
    for lang in ("en", "nl"):
        meta = ROOT / f"data/processed/gobierno_pap_{lang}.meta.tsv"
        counts[lang] = Counter(l.rstrip("\n").split("\t")[0] for l in open(meta, encoding="utf-8")) if meta.exists() else Counter()
    rows = []
    for l in open(ROOT / "data/raw/gobierno_aw/pages.jsonl", encoding="utf-8"):
        d = json.loads(l)
        u = d["pap_url"]
        full = lambda x: (base + x if x and x.startswith("/") else x) or ""  # noqa: E731
        rows.append([full(u), full(d.get("en_url")), full(d.get("nl_url")), counts["en"][u], counts["nl"][u]])
    write_tsv(OUT / "gov_url_pairs.tsv", ["pap_url", "en_url", "nl_url", "pairs_en", "pairs_nl"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nllb_gz", help="allenai/nllb eng_Latn-pap_Latn.gz (2.4 GB) from "
                                      "https://storage.googleapis.com/allennlp-data-bucket/nllb/eng_Latn-pap_Latn.gz")
    ap.add_argument("--skip_nllb", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    news_urls()
    archive_ids()
    gov_url_pairs()
    if not args.skip_nllb:
        if not args.nllb_gz:
            ap.error("--nllb_gz is required unless --skip_nllb")
        nllb_index(args.nllb_gz)


if __name__ == "__main__":
    main()
