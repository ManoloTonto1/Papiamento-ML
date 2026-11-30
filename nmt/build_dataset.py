"""Build training TSVs (eng<TAB>pap) from the raw corpora.

stage1_raw.tsv: the top N pairs of the OPUS NLLB mined corpus (large, noisy, mostly Curaçao spelling).
stage2.tsv: small clean human-made corpora (Tatoeba, translatewiki, wikimedia, QED); the own 2022 pairs are not used.
stage_aruba.tsv: Aruban-spelling pairs (ARUBAGOV33 lexicon, Lago 1953, gobierno.aw pap-en, StoryWeaver), without
the own 2022 pairs (build only these with --only_aruban). nld_pap.tsv: gobierno.aw Dutch-Papiamento pairs (nld<TAB>pap). Local-only.

Any pair whose English or Papiamento side appears in a held-out split (dev, test, FLORES) is dropped, so the scores stay honest.
"""
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, SPLITS, OUT = ROOT / "data/raw/opus", ROOT / "data/splits", ROOT / "data/processed"
CLEAN_CORPORA = ["Tatoeba", "translatewiki", "wikimedia", "QED"]
HELD_OUT_SPLITS = ["dev", "test", "flores_dev", "flores_devtest", "aruba_sent_test"]
URL_OR_JUNK = re.compile(r"https?://|www\.|@|\{\{|\}\}|<[^>]+>|\|")


def norm(s):
    return " ".join(s.lower().split())


def read_corpus(name):
    d = RAW / name
    eng, pap = next(d.glob("*.en")), next(d.glob("*.pap"))
    scores = next(d.glob("*.scores"), None)
    with eng.open(encoding="utf-8") as fe, pap.open(encoding="utf-8") as fp:
        fs = scores.open() if scores else None
        for e, p in zip(fe, fp):
            score = float(fs.readline().split()[0]) if fs else 0.0
            yield e.strip(), p.strip(), score


def held_out():
    keys = set()
    for split in HELD_OUT_SPLITS:
        path = SPLITS / f"{split}.tsv"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            e, p = line.split("\t")
            keys |= {norm(e), norm(p)}
    return keys


def keep(e, p, blocked):
    if not e or not p or "\t" in e or "\t" in p or norm(e) == norm(p):
        return False
    ne, np_ = len(e.split()), len(p.split())
    if not (1 <= ne <= 60 and 1 <= np_ <= 60) or max(ne, np_) / min(ne, np_) > 2.5:
        return False
    if URL_OR_JUNK.search(e) or URL_OR_JUNK.search(p):
        return False
    if sum(c.isalpha() for c in e + p) < 0.6 * len(e + p):
        return False
    return norm(e) not in blocked and norm(p) not in blocked


def write(path, rows):
    path.write_text("".join(f"{e}\t{p}\n" for e, p in rows), encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(rows)} pairs")


# Aruban-spelling pairs (local-only sources, see data/processed/*): file -> (description, oversample)
ARUBAN_PAIRS = {
    "aruba_lexicon.tsv": ("ARUBAGOV33 word list, machine-drafted English glosses (CC BY 4.0)", 1),
    "lago1953_eng_pap.tsv": ("Lago 1953 dictionary, spelling normalised to AB 2018 (copyright unclear, local)", 1),
    "gobierno_pap_en.tsv": ("gobierno.aw aligned pap-en (copyright reserved, local)", 3),
    "storyweaver_eng_pap.tsv": ("StoryWeaver Aruban books aligned with English originals (CC BY 4.0)", 3),
}


def build_aruban(blocked):
    """stage_aruba.tsv (eng<TAB>pap): all Aruban-spelling pairs (not the own 2022 pairs); nld_pap.tsv (nld<TAB>pap)."""
    rows, seen = [], set()
    for name, (_, times) in ARUBAN_PAIRS.items():
        path = OUT / name
        if not path.exists():
            continue
        part = []
        for line in path.read_text(encoding="utf-8").splitlines():
            x = line.split("\t")
            if len(x) != 2:
                continue
            e, p = x[0].strip(), x[1].strip()
            if e and p and norm(e) not in blocked and norm(p) not in blocked and (norm(e), norm(p)) not in seen:
                seen.add((norm(e), norm(p)))
                part.append((e, p))
        print(f"  {name}: {len(part)} pairs x{times}")
        rows += part * times
    # the user's own 2022 pairs (data/splits/train.tsv) are left out: judged too poor in quality
    write(OUT / "stage_aruba.tsv", rows)
    nl = []
    src = OUT / "gobierno_pap_nl.tsv"
    if src.exists():
        for line in src.read_text(encoding="utf-8").splitlines():
            n, p = line.split("\t")
            if norm(p) not in blocked and norm(n) not in blocked:
                nl.append((n, p))
        write(OUT / "nld_pap.tsv", nl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nllb_n", type=int, default=1_000_000, help="top pairs to take from the mined NLLB corpus (filtered further by score_pairs.py)")
    ap.add_argument("--only_aruban", action="store_true", help="only (re)build stage_aruba.tsv and nld_pap.tsv")
    ap.add_argument("--skip_stage1", action="store_true", help="do not rewrite stage1_raw.tsv")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    blocked = held_out()
    build_aruban(blocked)
    if args.only_aruban:
        return

    if not args.skip_stage1:
        # stage 1: mined data. The OPUS file is already sorted by alignment score, best first, so take the first N that pass
        seen_e, seen_p, best = set(), set(), []
        for e, p, _ in read_corpus("NLLB"):
            if not keep(e, p, blocked):
                continue
            he, hp = hash(norm(e)), hash(norm(p))
            if he not in seen_e and hp not in seen_p:
                seen_e.add(he)
                seen_p.add(hp)
                best.append((e, p))
                if len(best) == args.nllb_n:
                    break
        write(OUT / "stage1_raw.tsv", best)

    # stage 2: small clean human-made corpora
    rows, seen = [], set()
    for name in CLEAN_CORPORA:
        for e, p, _ in read_corpus(name):
            if keep(e, p, blocked) and (norm(e), norm(p)) not in seen:
                seen.add((norm(e), norm(p)))
                rows.append((e, p))
    # the user's own 2022 pairs (data/splits/train.tsv) are no longer used: judged too poor in quality
    write(OUT / "stage2.tsv", rows)


if __name__ == "__main__":
    main()
