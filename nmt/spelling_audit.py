"""Flag Papiamento tokens that are not in the official Aruban word list (AB 2018) and propose a correction.

Lexicon: ARUBAGOV33/papiamento (data/raw/arubagov33): words (lemma + alt), verb_forms, names, loanwords,
closed_classes, numbers. A token is accepted when it, its accent-stripped form, or its stem before the
plural suffix -nan is in the lexicon.

Suggestions, most confident first:
 1. curacao_to_aruba: nmt/education.py SpellingConverter (variants.jsonl + Curaçao->Aruban rules k>c, -shon>-cion,
    s>c, -u>-o, -i>-y, -at>-ad, ks>x, accent drop), only when the result is in the AB 2018 list;
 2. old_spelling: pre-1976 / Dutch-influenced spellings (nj>ñ, oe>u, j>y, -mentu>-mento, doubled consonants),
    only when the result is in the list;
 3. edit_distance: lexicon words at distance <= 2 of the token or its old-spelling-normalised forms that occur
    >= 3 times in the Aruban corpus data/mono/pap_aw.txt. Confident only for a unique distance-1 word seen >= 10
    times, same length and first letter, while the token itself is (nearly) unseen; otherwise the best by (distance, corpus frequency) with alternatives in the reason.
 Tokens that occur >= 20 times in the Aruban corpus are marked "attested" and never confident: they are
 probably valid words missing from the AB 2018 list (inflections, loans, names).
Tokens with no suggestion are still listed (reason "not in AB 2018"): they may be inflections, loans or names.

Output (default): data/splits/spelling_review.tsv with columns
  split, line, eng, pap, token, suggestion, reason, confident
The original splits are not modified.

Usage: python nmt/spelling_audit.py [--inputs data/splits/train.tsv data/splits/dev.tsv data/splits/test.tsv]
       python nmt/spelling_audit.py --inputs some.txt --out review.tsv   (plain text: one Papiamento line each)
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from rapidfuzz import process

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "nmt"))
from education import SpellingConverter, strip_accents  # noqa: E402

AG = ROOT / "data/raw/arubagov33"
TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def load_lexicon():
    words = set()

    def add(s):
        for w in TOKEN.findall((s or "").lower()):
            words.add(w)
            words.add(strip_accents(w))

    for name, keys in [("words", ["lemma", "alt"]), ("verb_forms", ["form", "lemma"]), ("names", ["name"]),
                       ("loanwords", ["lemma"]), ("closed_classes", ["pap", "alt"]), ("numbers", ["pap", "alt"]),
                       ("calendar", ["pap"])]:
        p = AG / f"{name}.jsonl"
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            for k in keys:
                v = r.get(k)
                for x in (v if isinstance(v, list) else [v]):
                    add(x)
    return words


OLD_RULES = [
    ("nj>ñ", lambda s: s.replace("nj", "ñ")),
    ("oe>u", lambda s: s.replace("oe", "u")),
    ("j>y", lambda s: re.sub(r"j(?=[aeiou])", "y", s)),
    ("-mentu>-mento", lambda s: re.sub(r"mentu$", "mento", s)),
    ("-u>-o", lambda s: re.sub(r"u$", "o", s)),
    ("double consonant", lambda s: re.sub(r"([bcdfgklmnprst])\1", r"\1", s)),
    ("-ki>-que", lambda s: re.sub(r"ki$", "que", s)),
    ("dj>di", lambda s: s.replace("dj", "di")),
    ("tj>ch", lambda s: s.replace("tj", "ch")),
    ("sj>sh", lambda s: s.replace("sj", "sh")),
    ("k>c", lambda s: re.sub(r"k(?=[aou])", "c", s)),
    ("-shon>-cion", lambda s: s.replace("shon", "cion")),
    ("z>s", lambda s: s.replace("z", "s")),
    ("Spanish j>h", lambda s: re.sub(r"(?<=[aeiou])j(?=[aeiou])", "h", s)),
    ("v>b", lambda s: s.replace("v", "b")),
]


def old_spelling(tok, lex):
    """Try single rules, then pairs of rules, return (candidate, rules) when the result is in the lexicon."""
    for i, (n1, f1) in enumerate(OLD_RULES):
        c = f1(tok)
        if c != tok and c in lex:
            return c, n1
    for i, (n1, f1) in enumerate(OLD_RULES):
        for n2, f2 in OLD_RULES[i + 1:]:
            c = f2(f1(tok))
            if c != tok and c in lex:
                return c, f"{n1}, {n2}"
    return None, None


class Auditor:
    def __init__(self):
        self.lex = load_lexicon()
        self.conv = SpellingConverter()
        self.lex_list = sorted(w for w in self.lex if len(w) > 1)
        freq_path = ROOT / "data/mono/pap_aw.txt"
        self.freq = collections.Counter()
        if freq_path.exists():
            with freq_path.open(encoding="utf-8") as f:
                for line in f:
                    self.freq.update(t.lower() for t in TOKEN.findall(line))
        self.cache = {}

    def known(self, t):
        t = t.lower().replace("’", "'")
        cands = {t, strip_accents(t)}
        for c in list(cands):
            if c.endswith("nan") and len(c) > 5:
                cands.add(c[:-3])
            if "'" in c:  # contractions: p'esey, n'e, cu'n
                cands.update(c.split("'"))
        return any(c in self.lex for c in cands if c)

    def edit_suggestion(self, lt):
        """Lexicon words within edit distance 2 of the token (or of its old-spelling-normalised forms)."""
        stripped = strip_accents(lt)
        forms = {stripped}
        for _, f in OLD_RULES:
            forms.add(f(stripped))
        hits = {}
        for form in forms:
            for w, d, _ in process.extract(form, self.lex_list, scorer=Levenshtein.distance, score_cutoff=2, limit=50):
                if abs(len(w) - len(form)) <= 2 and self.freq[w] >= 3:
                    hits[w] = min(d + (form != stripped) * 0, hits.get(w, 9))
        own = self.freq[lt]
        if not hits:
            if own >= 20:
                return None, f"not in AB 2018 but attested {own}x in the Aruban corpus (probably fine)", False
            return None, "not in AB 2018", False
        ranked = sorted(hits.items(), key=lambda x: (x[1], -self.freq[x[0]], x[0]))
        alts = ", ".join(f"{w}(d{d},f{self.freq[w]})" for w, d in ranked[:5])
        best, d = ranked[0]
        d1 = [w for w, dd in ranked if dd == 1]
        if own >= 20:
            return best, f"attested {own}x in the Aruban corpus; similar AB 2018 words: {alts}", False
        if (len(d1) == 1 and self.freq[d1[0]] >= 10 and own < 3 and len(d1[0]) == len(stripped)
                and d1[0][0] == stripped[0]):  # a one-letter substitution (OCR/typo-like), not a different word
            return d1[0], f"edit_distance 1, unique frequent AB 2018 word: {alts}", True
        return best, f"edit_distance <=2, ranked by Aruban corpus frequency: {alts}", False

    def suggest(self, tok):
        """Return (suggestion, reason, confident)."""
        if tok in self.cache:
            return self.cache[tok]
        lt = tok.lower()
        res = (None, "not in AB 2018", False)
        new, reason = self.conv.convert_word(lt)
        if reason and new.lower() != lt:
            res = (new.lower(), "curacao_to_aruba: " + reason, True)
        else:
            c, rules = old_spelling(strip_accents(lt), self.lex)
            if c:
                res = (c, f"old_spelling: {rules} (in AB 2018 word list)", True)
            else:
                res = self.edit_suggestion(lt)
        self.cache[tok] = res
        return res


def read_rows(path):
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split("\t")
        if len(parts) >= 2:
            yield i, parts[0], parts[1]
        elif parts and parts[0]:
            yield i, "", parts[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=[f"data/splits/{s}.tsv" for s in ("train", "dev", "test")])
    ap.add_argument("--out", default="data/splits/spelling_review.tsv")
    args = ap.parse_args()
    aud = Auditor()
    rows, n_tokens, flagged_counter = [], 0, collections.Counter()
    for inp in args.inputs:
        path = ROOT / inp if not Path(inp).is_absolute() else Path(inp)
        split = path.stem
        for i, eng, pap in read_rows(path):
            for k, tok in enumerate(TOKEN.findall(pap)):
                n_tokens += 1
                if len(tok) == 1 and tok.lower() in "aey":
                    continue
                if (len(tok) > 1 and tok.isupper()) or (k > 0 and tok[0].isupper()):
                    continue  # acronyms (PPA, NV) and names in running text
                if aud.known(tok):
                    continue
                sug, reason, conf = aud.suggest(tok)
                rows.append((split, i, eng, pap, tok, sug or "", reason, "yes" if conf else "no"))
                flagged_counter[(tok.lower(), sug or "", "yes" if conf else "no")] += 1
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    with out.open("w", encoding="utf-8") as f:
        f.write("split\tline\teng\tpap\ttoken\tsuggestion\treason\tconfident\n")
        for r in rows:
            f.write("\t".join(str(x).replace("\t", " ") for x in r) + "\n")
    n_conf = sum(r[7] == "yes" for r in rows)
    n_sug = sum(bool(r[5]) for r in rows)
    print(f"{n_tokens} Papiamento tokens, {len(rows)} flagged ({len(rows) / max(1, n_tokens):.1%}); "
          f"{n_sug} with a suggestion, {n_conf} confident. Unique flagged: {len({r[4].lower() for r in rows})}")
    print(f"wrote {out}")
    print("most frequent flagged tokens (token -> suggestion [confident]):")
    for (t, s, c), n in flagged_counter.most_common(40):
        print(f"  {n:3d}  {t} -> {s or '-'} [{c}]")


if __name__ == "__main__":
    main()
