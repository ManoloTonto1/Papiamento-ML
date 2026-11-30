"""Build data/processed/round3.tsv: tagged back-translation + round2b data (local/app use only).

  bt       data/processed/bt/bt_pairs.tsv (synthetic eng <- real Aruban pap). Filtered: English not empty,
           not a copy of the Papiamento, word-length ratio 0.5-2.0, no 3-gram repeated 3+ times (hallucination
           loops). The English side gets a "<bt> " prefix (tagged back-translation, Caswell et al. 2019), and the
           rows carry source tag "bt" so train.py --eng2pap_only bt uses them for eng->pap only.
  round2b  data/processed/round2b.tsv repeated --r2_repeat times, so rows are mixed about 1:1 with --bt_n.
Because the bt rows come partly from a copyrighted local news site, round3 and its models must not be published.
"""
import argparse
import random
import re
from collections import Counter
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "data/processed"


def bad(eng, pap):
    e, p = eng.split(), pap.split()
    if not e or eng.strip().lower() == pap.strip().lower():
        return "empty_or_copy"
    if not 0.5 <= len(e) / len(p) <= 2.0:
        return "length_ratio"
    grams = Counter(tuple(e[i : i + 3]) for i in range(len(e) - 2))
    if grams and grams.most_common(1)[0][1] >= 3:
        return "repetition"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bt_n", type=int, default=90_000)
    ap.add_argument("--r2_repeat", type=int, default=3)
    ap.add_argument("--out", default="round3.tsv")
    args = ap.parse_args()

    bt, why = [], Counter()
    for line in open(P / "bt/bt_pairs.tsv", encoding="utf-8"):
        eng, pap, src = line.rstrip("\n").split("\t")
        reason = bad(eng, pap)
        if reason:
            why[reason] += 1
            continue
        bt.append((f"<bt> {eng}", pap, "bt"))
    print(f"bt kept {len(bt)}, dropped {dict(why)}")
    rng = random.Random(0)
    bt = rng.sample(bt, min(args.bt_n, len(bt)))
    r2 = [tuple(l.rstrip("\n").split("\t")) for l in open(P / "round2b.tsv", encoding="utf-8")] * args.r2_repeat
    rows = bt + r2
    rng.shuffle(rows)
    with open(P / args.out, "w", encoding="utf-8") as f:
        f.writelines("\t".join(r) + "\n" for r in rows)
    print(f"{args.out}: {len(rows)} rows ({len(bt)} bt, {len(r2)} round2b x{args.r2_repeat}); "
          f"training examples = {len(bt) + 2 * len(r2)}")


if __name__ == "__main__":
    main()
