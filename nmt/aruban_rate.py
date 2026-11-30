"""Aruban-spelling conformity of Papiamento text against the AB 2018 lexicon.

"Aruban lexicon rate" = % of word tokens (letters only, lowercased) found in the AB 2018 lists
(words lemma+alt, verb_forms, names, loanwords, closed_classes, numbers), accepting accent-stripped
matches. Scores eng->pap hypothesis files written by `evaluate.py --hyps_out` (src<TAB>ref<TAB>hyp),
raw and after pap-app's Curaçao->Aruban converter (education.to_aruban), plus BLEU/chrF++ of both.

Usage: python nmt/aruban_rate.py checkpoints/hyps/*.eng2pap.tsv
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import sacrebleu

sys.path.insert(0, str(Path(__file__).parent))
from education import to_aruban  # noqa: E402

LEX_DIR = Path(__file__).parent.parent / "data/raw/arubagov33"
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")


def strip_accents(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def load_lexicon():
    fields = {"words": ("lemma", "alt"), "verb_forms": ("form", "lemma"), "names": ("name",),
              "loanwords": ("lemma",), "closed_classes": ("pap", "alt"), "numbers": ("pap", "alt")}
    lex = set()
    for name, keys in fields.items():
        for line in open(LEX_DIR / f"{name}.jsonl", encoding="utf-8"):
            row = json.loads(line)
            for k in keys:
                vals = row.get(k) or []
                for v in [vals] if isinstance(vals, str) else vals:
                    for w in WORD.findall(v.lower()):
                        lex.update((w, strip_accents(w)))
    return lex


def rate(texts, lex):
    toks = [w for t in texts for w in WORD.findall(t.lower())]
    hit = sum(w in lex or strip_accents(w) in lex for w in toks)
    return 100 * hit / max(len(toks), 1)


def main():
    lex = load_lexicon()
    print(f"lexicon: {len(lex)} forms")
    print(f"{'file':55s} {'ref%':>6s} {'hyp%':>6s} {'conv%':>6s}  {'BLEU':>5s}/{'chrF++':>6s} -> converted")
    for path in sys.argv[1:]:
        rows = [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8")]
        refs, hyps = [r[1] for r in rows], [r[2] for r in rows]
        conv = [to_aruban(h) for h in hyps]
        b = lambda h: (sacrebleu.corpus_bleu(h, [refs]).score, sacrebleu.corpus_chrf(h, [refs], word_order=2).score)
        (b1, c1), (b2, c2) = b(hyps), b(conv)
        print(f"{Path(path).name:55s} {rate(refs, lex):6.1f} {rate(hyps, lex):6.1f} {rate(conv, lex):6.1f}  "
              f"{b1:5.1f}/{c1:6.1f} -> {b2:5.1f}/{c2:6.1f}")


if __name__ == "__main__":
    main()
