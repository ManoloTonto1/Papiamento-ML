"""Turn the hand-made `english - papiamento` files into clean TSV splits.

Unlike src/1_dataCleaner.py this keeps casing, accents and ñ: the tokenizer handles them.
Writes data/splits/{train,dev,test}.tsv (eng<TAB>pap), split by a fixed seed.
"""
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = [ROOT / "legacy" / "data.txt", ROOT / "legacy" / "test.txt"]
OUT = ROOT / "data" / "splits"
DEV, TEST = 100, 300


def parse(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.count("-") != 1:
            continue
        eng, pap = (" ".join(s.split()) for s in line.split("-"))
        if eng and pap:
            yield eng, pap


def main():
    seen, pairs = set(), []
    for src in SOURCES:
        for eng, pap in parse(src):
            key = (eng.lower(), pap.lower())
            if key not in seen:
                seen.add(key)
                pairs.append((eng, pap))
    random.Random(13).shuffle(pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    splits = {"test": pairs[:TEST], "dev": pairs[TEST : TEST + DEV], "train": pairs[TEST + DEV :]}
    for name, rows in splits.items():
        (OUT / f"{name}.tsv").write_text("".join(f"{e}\t{p}\n" for e, p in rows), encoding="utf-8")
        print(f"{name}: {len(rows)}")


if __name__ == "__main__":
    main()
