"""Build the "everyday_sentences" config of the HF dataset from the Claude-written Track A pairs.

Input:  data/claude_pairs/batch_*.tsv (id, eng, pap, track, direction, source, confidence, notes; QUOTE_NONE)
Output: hf/dataset/data/everyday_sentences_{train,validation,test}.tsv, 80/10/10 by id with a fixed seed.
Columns: id, eng, pap, confidence, source, notes. source = claude_original (sentence written by Claude) or
tatoeba_en (English sentence from Tatoeba, CC BY 2.0 FR; Papiamento written by Claude).
"""
import csv
import glob
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "hf" / "dataset" / "data"
COLS = ["id", "eng", "pap", "confidence", "source", "notes"]
SEED = 20261130


def main():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data/claude_pairs/batch_*.tsv"))):
        with open(f, encoding="utf-8") as fh:
            rows += [r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE) if r["track"] == "A"]
    ids = sorted({r["id"] for r in rows})
    if len(ids) != len(rows):
        sys.exit("duplicate ids in Track A")
    for r in rows:
        for c in COLS:
            if "\t" in (r[c] or "") or "\n" in (r[c] or ""):
                sys.exit(f"tab/newline inside {r['id']}.{c}")
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    cut1, cut2 = int(n * 0.8), int(n * 0.9)
    split_of = {i: ("train" if k < cut1 else "validation" if k < cut2 else "test") for k, i in enumerate(ids)}
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        part = sorted((r for r in rows if split_of[r["id"]] == split), key=lambda r: r["id"])
        with open(OUT / f"everyday_sentences_{split}.tsv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")  # standard CSV quoting,
            w.writerow(COLS)                                                                    # so "..." survive loaders
            w.writerows([r[c] or "" for c in COLS] for r in part)
        conf = {c: sum(r["confidence"] == c for r in part) for c in ("high", "medium", "low")}
        print(f"everyday_sentences_{split}.tsv: {len(part)} rows {conf}")


if __name__ == "__main__":
    main()
