"""Build the Dutch-Papiamento parallel set (issue #11): data/processed/nld_pap_v2.tsv (nld, pap, source, orthography).

Inputs:
  data/raw/opus_nl/<corpus>/<corpus>.nl-pap.{nl,pap}  direct nl-pap OPUS corpora (Tatoeba, wikimedia, translatewiki, Ubuntu).
      OPUS has no nl-pap bitext for NLLB, CCMatrix, CCAligned/MultiCCAligned, XLEnt, WikiMatrix, bible-uedin, GNOME or
      KDE4 (checked 2026-12-01). QED has 26 nl-pap pairs but is research-only and is never used.
  data/processed/gobierno_pap_nl.tsv  (nl<TAB>pap) gobierno.aw pairs from nmt/align_gobierno.py, source=gobierno.
  data/raw/flores200_nld/flores200_dataset/{dev,devtest}/nld_Latn.*  Dutch FLORES-200 side, line-aligned with
      data/splits/flores_{dev,devtest}.tsv; written to data/splits/flores_{dev,devtest}_nld_pap.tsv.

Filters, in order, each counted per corpus in data/processed/nld_pap_v2.stats.json:
  1. empty: either side empty, or both sides the same text.
  2. length: 1-80 words per side, word ratio <= 2.5 (and char ratio <= 3 when a side has >= 20 chars),
     no URLs/markup, >= 50% letters.
  2b. numbers: both sides must contain the same set of digit strings (catches misaligned wikimedia sentences).
  3. duplicate: same (nld, pap) after normalising case and spacing (first occurrence wins; gobierno goes first).
  4. heldout: Papiamento or Dutch side equals a held-out sentence (dev, test, FLORES dev/devtest in eng/pap/nld), or the
     Papiamento side shares an 8-word sequence with a FLORES Papiamento sentence.
  5. langid: GlotLID top-1 label must be pap_Latn (pap side) and nld_Latn (nld side); --min_p (default 0) adds a
     probability floor.
  6. Orthography of the pap side with clean_mono.ortho_counts/label: aw, cw or mixed. Pairs without any marker ("unk")
     become "mixed", except gobierno pairs, which inherit "aw" (Aruban by origin, as clean_mono does for gobierno pages).
Mined sets (none exist for nl-pap today) would be capped at --mined_cap after these filters.

CPU only. Run: CUDA_VISIBLE_DEVICES="" .venv/bin/python -I nmt/build_nld_pap.py
"""
import argparse
import collections
import importlib.util
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_NL, SPLITS, OUT = ROOT / "data/raw/opus_nl", ROOT / "data/splits", ROOT / "data/processed"
FLORES_NLD = ROOT / "data/raw/flores200_nld/flores200_dataset"
GLOTLID = ROOT / "models/glotlid/model.bin"
OPUS_CORPORA = ["Tatoeba", "wikimedia", "translatewiki", "Ubuntu"]
MINED = {"NLLB", "CCMatrix", "CCAligned", "MultiCCAligned"}
HELD_OUT = ["dev", "test", "flores_dev", "flores_devtest", "aruba_sent_test"]
URL_OR_JUNK = re.compile(r"https?://|www\.|@|\{\{|\}\}|<[^>]+>|\||%[sd]|\$\d|&\w+;")
REF = re.compile(r"\s*\[\d+\]")
NUM = re.compile(r"\d+")

# reuse the orthography labeller of the monolingual cleaner (import by path: -I drops nmt/ from sys.path)
_spec = importlib.util.spec_from_file_location("clean_mono", ROOT / "nmt/clean_mono.py")
clean_mono = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clean_mono)


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).lower().split())


def tidy(s):
    return " ".join(REF.sub("", unicodedata.normalize("NFC", s)).split())


def read_opus(name):
    d = RAW_NL / name
    with open(d / f"{name}.nl-pap.nl", encoding="utf-8") as fn, open(d / f"{name}.nl-pap.pap", encoding="utf-8") as fp:
        for n, p in zip(fn, fp):
            yield n, p


def read_tsv(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        x = line.split("\t")
        if len(x) == 2:
            yield x[0], x[1]


def flores_pairs(split):
    """(nld, pap) for a FLORES split, pap taken from data/splits/flores_<split>.tsv; None if not line-aligned."""
    nld_path = FLORES_NLD / split / f"nld_Latn.{split}"
    pap_path = FLORES_NLD / split / f"pap_Latn.{split}"
    if not nld_path.exists():
        return None
    nld = [l.strip() for l in nld_path.read_text(encoding="utf-8").splitlines()]
    raw_pap = [l.strip() for l in pap_path.read_text(encoding="utf-8").splitlines()]
    ours = [l.split("\t")[1].strip() for l in (SPLITS / f"flores_{split}.tsv").read_text(encoding="utf-8").splitlines()]
    if not (len(nld) == len(raw_pap) == len(ours)) or any(norm(a) != norm(b) for a, b in zip(raw_pap, ours)):
        return None
    return list(zip(nld, ours))


def held_out(flores_nld):
    keys, flores_pap = set(), []
    for split in HELD_OUT:
        path = SPLITS / f"{split}.tsv"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            x = line.split("\t")
            keys |= {norm(v) for v in x[:2]}
            if split.startswith("flores") and len(x) > 1:
                flores_pap.append(x[1])
    keys |= {norm(s) for s in flores_nld}
    grams = set()
    for s in flores_pap:
        w = norm(s).split()
        grams |= {" ".join(w[i : i + 8]) for i in range(len(w) - 7)}
    return keys, grams


def length_ok(n, p):
    wn, wp = len(n.split()), len(p.split())
    if not (1 <= wn <= 80 and 1 <= wp <= 80) or max(wn, wp) / min(wn, wp) > 2.5:
        return False
    if max(len(n), len(p)) >= 20 and max(len(n), len(p)) / max(1, min(len(n), len(p))) > 3:
        return False
    if URL_OR_JUNK.search(n) or URL_OR_JUNK.search(p):
        return False
    both = n + p
    return sum(c.isalpha() for c in both) >= 0.5 * len(both)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_p", type=float, default=0.0, help="GlotLID top-1 probability needed on each side (0: top-1 label only; 0.5 drops ~240 good short gobierno pairs)")
    ap.add_argument("--mined_cap", type=int, default=200_000)
    ap.add_argument("--out", default=str(OUT / "nld_pap_v2.tsv"))
    args = ap.parse_args()

    import fasttext

    lid = fasttext.load_model(str(GLOTLID))

    def lang(s):
        # low-level call: fasttext's numpy wrapper breaks under NumPy 2
        (p, label), = lid.f.predict(s.replace("\n", " ") + "\n", 1, 0.0, "strict")
        return label.replace("__label__", ""), p

    # evaluation files first: their Dutch side also joins the held-out set
    flores_nld, flores_info = [], {}
    for split in ("dev", "devtest"):
        pairs = flores_pairs(split)
        flores_info[split] = len(pairs) if pairs else "not aligned / missing"
        if pairs:
            flores_nld += [n for n, _ in pairs]
            out = SPLITS / f"flores_{split}_nld_pap.tsv"
            out.write_text("".join(f"{n}\t{p}\n" for n, p in pairs), encoding="utf-8")
            print(f"{out.relative_to(ROOT)}: {len(pairs)} rows")
    keys, grams = held_out(flores_nld)

    sources = [("gobierno", read_tsv(OUT / "gobierno_pap_nl.tsv"))]
    sources += [(c, read_opus(c)) for c in OPUS_CORPORA if (RAW_NL / c).exists()]
    stats, rows, seen = {}, [], set()
    lid_labels = collections.defaultdict(collections.Counter)
    for src, it in sources:
        st = collections.Counter()
        kept = []
        for n, p in it:
            st["0_raw"] += 1
            n, p = tidy(n), tidy(p)
            if not n or not p or norm(n) == norm(p):
                st["drop_1_empty_or_identical"] += 1
                continue
            if not length_ok(n, p):
                st["drop_2_length_or_junk"] += 1
                continue
            if set(NUM.findall(n)) != set(NUM.findall(p)):
                st["drop_2b_number_mismatch"] += 1
                continue
            k = (norm(n), norm(p))
            if k in seen:
                st["drop_3_duplicate"] += 1
                continue
            seen.add(k)
            w = k[1].split()
            if k[0] in keys or k[1] in keys or any(" ".join(w[i : i + 8]) in grams for i in range(len(w) - 7)):
                st["drop_4_heldout"] += 1
                continue
            (ln, pn), (lp, pp) = lang(n), lang(p)
            if lp != "pap_Latn" or pp < args.min_p:
                st["drop_5_langid_pap_side"] += 1
                lid_labels[src]["pap_side:" + lp] += 1
                continue
            if ln != "nld_Latn" or pn < args.min_p:
                st["drop_5_langid_nld_side"] += 1
                lid_labels[src]["nld_side:" + ln] += 1
                continue
            o = clean_mono.label(*clean_mono.ortho_counts(p))
            if o == "unk":
                st["ortho_unmarked"] += 1
                o = "aw" if src == "gobierno" else "mixed"
            kept.append((n, p, src, o))
        if src in MINED and len(kept) > args.mined_cap:
            st["drop_6_mined_cap"] = len(kept) - args.mined_cap
            kept = kept[: args.mined_cap]  # OPUS mined files are sorted by alignment score, best first
        st["kept"] = len(kept)
        for o in ("aw", "cw", "mixed"):
            st[f"ortho_{o}"] = sum(r[3] == o for r in kept)
        stats[src] = dict(sorted(st.items()))
        rows += kept
        print(src, stats[src])

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("nld\tpap\tsource\torthography\n")
        f.writelines("\t".join(r) + "\n" for r in rows)
    total = {"kept": len(rows), **{f"ortho_{o}": sum(r[3] == o for r in rows) for o in ("aw", "cw", "mixed")}}
    total["kept_without_gobierno"] = sum(r[2] != "gobierno" for r in rows)
    summary = {
        "output": str(Path(args.out).relative_to(ROOT)),
        "filters": {"length": "1-80 words, word ratio <= 2.5, char ratio <= 3, no URLs/markup, >= 50% letters",
                    "numbers": "same set of digit strings on both sides",
                    "langid": f"GlotLID top-1 pap_Latn / nld_Latn with p >= {args.min_p}",
                    "heldout": "exact match with dev/test/FLORES (eng, pap, nld) or 8-gram overlap with FLORES pap",
                    "orthography": "clean_mono.ortho_counts/label; unmarked -> mixed (gobierno -> aw)",
                    "mined_cap": args.mined_cap},
        "opus_not_available_for_nl_pap": sorted(["NLLB", "CCMatrix", "CCAligned", "MultiCCAligned", "XLEnt", "WikiMatrix",
                                                "bible-uedin", "GNOME", "KDE4"]),
        "excluded": {"QED": "26 nl-pap pairs on OPUS; research-only licence, never used"},
        "per_source": stats,
        "langid_drop_labels": {k: dict(v.most_common(8)) for k, v in lid_labels.items()},
        "total": total,
        "flores_nld_pap": flores_info,
    }
    Path(args.out).with_suffix(".stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("total", total)


if __name__ == "__main__":
    main()
