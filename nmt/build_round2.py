"""Build data/processed/round2.tsv (eng<TAB>pap<TAB>source) for the round-2 fine-tune from mvp_translator.

  stage2_aw.tsv                     x1
  stage3_extra_aw.tsv calendar      x3, numbers x3 (minus the held-out check items below)
  stage3_extra_aw.tsv gobierno      x2, minus the worst 10% by score_pairs (round2/gob_scored.tsv.scores)
  stage1_aw.tsv                     random 40k (seed 0)
Guard (all sources except stage2_aw): drop any row whose eng or pap side equals a dev/test/FLORES item (case-insensitive) or a held-out
check item. Also writes data/processed/round2/calnum_check.tsv: calendar/number pairs never seen in training
(HELDOUT) plus a few seen ones (SEEN) for a recall check.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from weekday_audit import bad_weekday  # noqa: E402

ROOT = Path(__file__).parent.parent
P = ROOT / "data/processed"
HELDOUT = {"every Wednesday", "on Saturday", "last Friday", "Today is Thursday.", "in March", "October 3, 2024",
           "15 June", "August 21, 2024", "twenty-nine days", "fifty-eight years", "73", "the fifth day",
           "eleven years", "ninety-nine days", "the twelfth day", "one and a half"}
SEEN = {"Monday", "Wednesday", "on Monday", "Friday", "January", "October", "twenty-one", "two years", "third"}


def tsv(path):
    with open(path, encoding="utf-8") as f:
        return [r for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1n", type=int, default=40_000, help="stage1_aw sample size")
    ap.add_argument("--out", default="round2.tsv")
    ap.add_argument("--weekday_filter", action="store_true",
                    help="drop stage1_aw rows whose English names a weekday the Papiamento side omits or changes")
    ap.add_argument("--stage2", default="stage2_aw.tsv", help="stage-2 file in data/processed (e.g. stage2_aw_clean.tsv)")
    ap.add_argument("--no_gobierno", action="store_true", help="leave out gobierno.aw pairs (all rights reserved)")
    args = ap.parse_args()
    guard = set()
    for name in ("dev", "test", "flores_dev", "flores_devtest"):
        for r in tsv(ROOT / f"data/splits/{name}.tsv"):
            guard.update((r[0].strip().lower(), r[1].strip().lower()))

    raw3, aw3 = tsv(P / "stage3_extra.tsv"), tsv(P / "stage3_extra_aw.tsv")
    assert len(raw3) == len(aw3)
    ranked = [tuple(l.rstrip("\n").split("\t")[1:3]) for l in open(P / "round2/gob_scored.tsv.scores", encoding="utf-8")]
    worst = set(ranked[len(ranked) - len(ranked) // 10:])

    check, parts = [], {"stage2_aw": [], "calendar": [], "numbers": [], "gobierno": [], "stage1_aw": []}
    for raw, aw in zip(raw3, aw3):
        src = raw[2]
        if src in ("calendar", "numbers") and (aw[0] in HELDOUT or aw[0] in SEEN):
            check.append((aw[0], aw[1], "HELDOUT" if aw[0] in HELDOUT else "SEEN"))
            if aw[0] in HELDOUT:
                continue
        if src == "gobierno" and (args.no_gobierno or (raw[0], raw[1]) in worst):
            continue
        if src in parts:
            parts[src].append((aw[0], aw[1]))
    parts["stage2_aw"] = [(r[0], r[1]) for r in tsv(P / args.stage2)]
    s1 = [(r[0], r[1]) for r in tsv(P / "stage1_aw.tsv")]
    if args.weekday_filter:
        n0 = len(s1)
        s1 = [r for r in s1 if not bad_weekday(*r)]
        print(f"weekday filter dropped {n0 - len(s1)} stage1_aw rows")
    parts["stage1_aw"] = random.Random(0).sample(s1, args.s1n)
    mult = {"stage2_aw": 1, "calendar": 3, "numbers": 3, "gobierno": 2, "stage1_aw": 1}

    held = {e.lower() for e, _, k in check if k == "HELDOUT"} | {p.lower() for _, p, k in check if k == "HELDOUT"}
    rows, dropped = [], 0
    for src, pairs in parts.items():
        for e, p in pairs:
            # stage2_aw is used as-is (same data the MVP trained on; it contains the user's train split,
            # which by construction shares single words with dev/test). Guard only the new sources.
            if src != "stage2_aw" and (e.strip().lower() in guard or p.strip().lower() in guard or e.lower() in held):
                dropped += 1
                continue
            rows += [(e, p, src)] * mult[src]
        print(f"{src:10s} unique={len(pairs):6d} x{mult[src]}")
    random.Random(1).shuffle(rows)
    with open(P / args.out, "w", encoding="utf-8") as f:
        f.writelines(f"{e}\t{p}\t{s}\n" for e, p, s in rows)
    with open(P / "round2/calnum_check.tsv", "w", encoding="utf-8") as f:
        f.writelines(f"{e}\t{p}\t{k}\n" for e, p, k in check)
    print(f"{args.out} rows={len(rows)} (guard dropped {dropped} unique pairs); "
          f"gobierno worst-10% removed={len(worst)}; check items={len(check)} "
          f"({sum(k == 'HELDOUT' for *_, k in check)} held out)")


if __name__ == "__main__":
    main()
