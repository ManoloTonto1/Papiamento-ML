"""Write *_aw.tsv copies of training files with the Papiamento side passed through education.to_aruban().

English side and any extra columns are kept unchanged. Reports % of Papiamento word tokens changed and the
AB 2018 lexicon rate before/after (see aruban_rate.py).

Usage: python nmt/make_aw_copies.py data/processed/stage1.tsv data/processed/stage2.tsv
"""
import difflib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from aruban_rate import WORD, load_lexicon, rate  # noqa: E402
from education import to_aruban  # noqa: E402


def main():
    lex = load_lexicon()
    for path in map(Path, sys.argv[1:]):
        out = path.with_name(path.stem + "_aw.tsv")
        before, after, changed_rows, tok_total, tok_changed, top = [], [], 0, 0, 0, Counter()
        with open(path, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
            for line in f:
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 2:
                    continue
                new = to_aruban(cols[1])
                a, b = WORD.findall(cols[1].lower()), WORD.findall(new.lower())
                tok_total += len(a)
                if new != cols[1]:
                    changed_rows += 1
                    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
                    for op, i1, i2, j1, j2 in sm.get_opcodes():
                        if op != "equal":
                            tok_changed += i2 - i1
                            if i2 - i1 == 1 and j2 - j1 == 1:
                                top[(a[i1], b[j1])] += 1
                before.append(cols[1])
                after.append(new)
                cols[1] = new
                g.write("\t".join(cols) + "\n")
        n = len(before)
        print(f"{path.name}: {n} rows -> {out.name}; rows changed {100*changed_rows/n:.1f}%; "
              f"tokens changed {100*tok_changed/max(tok_total,1):.1f}% of {tok_total}; "
              f"AB2018 lexicon rate {rate(before, lex):.1f}% -> {rate(after, lex):.1f}%")
        print("  top changes:", ", ".join(f"{x}>{y} ({c})" for (x, y), c in top.most_common(15)))


if __name__ == "__main__":
    main()
