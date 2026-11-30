"""Education helpers: Curaçao -> Aruban spelling converter and an English <-> Papiamento word lookup.

Data: ARUBAGOV33/papiamento (CC BY 4.0, "Papiamento Open Data contributors,
https://github.com/ARUBAGOV33/papiamento, CC BY 4.0"), in data/raw/arubagov33/:
  variants.jsonl     372 Curaçao -> Aruban spelling pairs (used first, exact)
  words.jsonl        16k Aruban lemmas (AB 2018 official word list) + verb_forms.jsonl + loanwords.jsonl:
                     the dictionary that rule-based conversions must land in
  rule_pack.json     barbarismos (Spanish/Dutch words to avoid), reported as suggestions only
and data/processed/aruba_lexicon.tsv (eng<TAB>pap, from nmt/build_aruba_lexicon.py; glosses are machine drafts).

Conversion per word (it cannot introduce errors into Aruban text):
 (1) a word already in the Aruban lexicon (AB 2018 word list + verb forms + loanwords) is never changed;
 (2) otherwise candidates come from function words (i->y, ku->cu, kon->con), the variant list, and the
     Curaçao->Aruban spelling rules (k>c, -shon>-cion, s>c, -u>-o, -i>-y, -at>-ad, ks>x, accents dropped, plural -nan);
     the first candidate that IS in the lexicon replaces the word;
 (3) otherwise the word is left unchanged.
Never changed: words in the lexicon, single letters other than the conjunction "i", all-caps tokens and letters
inside dotted abbreviations (A.S.U.), and text protected by a native-speaker ruling in
data/rulings/native_rulings.tsv (e.g. "sera" in "sera conoci"); rulings override the draft word lists.
Tests: python -m unittest tests/test_education.py
Entry points: SpellingConverter().convert(text) -> {"text", "changes", "suggestions"}, or the module-level
to_aruban(text) -> str.

Usage: python nmt/education.py spell "E komunikashon di e gobièrnu ku e pueblo ta importante."
       python nmt/education.py lookup school
"""
import argparse
import csv
import itertools
import json
import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AG = Path(os.environ.get("ARUBAGOV33_DIR") or ROOT / "data" / "raw" / "arubagov33")  # a clone of github.com/ARUBAGOV33/papiamento
LEXICON = ROOT / "data" / "processed" / "aruba_lexicon.tsv"
ATTRIBUTION = "ARUBAGOV33/papiamento: Papiamento Open Data contributors, https://github.com/ARUBAGOV33/papiamento, CC BY 4.0"

_WORD = re.compile(r"[A-Za-zÀ-ÿñÑ']+")
FIXED = {"i": "y", "ku": "cu", "kon": "con"}  # function words; "i" is the Curaçao conjunction "and"
# Curaçao weekday and month spellings -> Aruban forms of calendar.jsonl (AB 2018 p. 22). Keys are accent-stripped,
# so djabièrnè / djabierne and yanüari / yanuari both match.
CALENDAR_CW = {
    "djaluna": "dialuna", "djamars": "diamars", "djarason": "diaranson", "djaweps": "diahuebs",
    "djabierne": "diabierna", "djasabra": "diasabra", "djadumingu": "diadomingo",
    "yanuari": "januari", "februari": "februari", "febrüari": "februari", "mart": "maart", "aprel": "april",
    "yuni": "juni", "yuli": "juli", "ougustus": "augustus", "september": "september", "oktober": "october",
    "november": "november", "desember": "december",
}


def strip_accents(w):
    return "".join(c for c in unicodedata.normalize("NFD", w) if not unicodedata.combining(c)).replace("ñ", "ñ")


def keep_case(src, out):
    if src.isupper() and len(src) > 1:
        return out.upper()
    return out[0].upper() + out[1:] if src[:1].isupper() else out


def _jsonl(name):
    path = AG / name
    return [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []


RULINGS = ROOT / "data" / "rulings" / "native_rulings.tsv"


def load_rulings(path=RULINGS):
    """Native-speaker rulings: TSV with pattern (regex, case-insensitive), ruling ("keep"), date, source, note.
    A "keep" ruling protects the text its pattern matches from any conversion; rulings override the word lists."""
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    return [dict(r, regex=re.compile(r["pattern"], re.IGNORECASE)) for r in rows if r.get("pattern")]


class SpellingConverter:
    def __init__(self, rulings_path=RULINGS):
        self.rulings = load_rulings(rulings_path)
        self.variants = {}
        for v in _jsonl("variants.jsonl"):
            self.variants.setdefault(v["curacao"].lower(), (v["aruba"], v["pattern"]))
            self.variants.setdefault(strip_accents(v["curacao"].lower()), (v["aruba"], v["pattern"]))
        words = set()
        for w in _jsonl("words.jsonl"):
            words.update(x.lower() for x in [w["lemma"], *w.get("alt", [])])
        words.update(f["form"].lower() for f in _jsonl("verb_forms.jsonl"))
        words.update(l["lemma"].lower() for l in _jsonl("loanwords.jsonl"))
        self.calendar = {c["pap"].lower() for c in _jsonl("calendar.jsonl") if c.get("kind") in ("day", "month")}
        words.update(self.calendar)
        self.dictionary = {w for w in words if " " not in w}
        pack = json.loads((AG / "rule_pack.json").read_text()) if (AG / "rule_pack.json").exists() else {}
        self.barbarismos = {b["wrong"].lower(): b for b in pack.get("barbarismos", [])}

    def _rule_candidates(self, w):
        """Yield (candidate, rules) for the Curaçao->Aruban rules, most likely first."""
        base = strip_accents(w)
        steps = [("accent dropped", lambda s: s)]
        if "ks" in base:  # before k>c, which would otherwise turn ks into cs
            steps.append(("ks>x", lambda s: s.replace("ks", "x")))
        if "k" in base:
            steps.append(("k>c", lambda s: re.sub(r"k(?=[aou]|[lr]|$|[^aeiouy])", "c", re.sub(r"k(?=[ei])", "qu", s))))
        if base.endswith("shon") or "shon" in base:
            steps.append(("-shon>-cion", lambda s: s.replace("shon", "cion")))
        if re.search(r"s[ei]", base):
            steps.append(("s>c", lambda s: re.sub(r"s(?=[ei])", "c", s)))
            steps.append(("s>sc", lambda s: re.sub(r"(?<=[aeiou])s(?=[ei])", "sc", s)))  # disiplina -> disciplina
        if base.endswith("u"):
            steps.append(("-u>-o", lambda s: s[:-1] + "o"))
        if re.search(r"[aeiou]i$", base):
            steps.append(("-i>-y", lambda s: s[:-1] + "y"))
        if base.endswith("at"):
            steps.append(("-at>-ad", lambda s: s[:-2] + "ad"))
        optional = steps[1:]
        for n in range(len(optional) + 1):
            for combo in itertools.combinations(optional, n):
                s = base
                for _, f in combo:
                    s = f(s)
                yield s, [name for name, _ in combo] + (["accent dropped"] if base != w else [])

    def in_lexicon(self, word):
        return word.lower() in self.dictionary

    def convert_word(self, word):
        """Return (aruban_word, reason) or (word, None) when unchanged.

        Safe by construction: a word already in the Aruban lexicon (AB 2018 word list, verb forms, loanwords) is
        never changed, and a word is only replaced by a form that IS in the lexicon (plural -nan: its stem)."""
        lw = word.lower()
        if lw in self.dictionary:
            return word, None
        stem, suffix = (lw[:-3], "nan") if lw.endswith("nan") and len(lw) > 5 and lw[:-3] not in self.dictionary else (lw, "")
        candidates = []
        cal = CALENDAR_CW.get(strip_accents(lw))
        if cal and (cal in self.calendar or not self.calendar):
            return keep_case(word, cal), "calendar (AB 2018 day/month name)"
        if lw in FIXED:
            candidates.append((FIXED[lw], "", "function word"))
        for key, sfx in ((lw, ""), (stem, suffix)):
            if key in self.variants:
                candidates.append((self.variants[key][0].lower(), sfx, f"variant list ({self.variants[key][1]})"))
        candidates += [(c, suffix, "rule " + ", ".join(r or ["accent dropped"])) for c, r in self._rule_candidates(stem)]
        for cand, sfx, reason in candidates:
            if cand in self.dictionary and cand + sfx != lw:
                return keep_case(word, cand + sfx), reason + (", plural" if sfx else "") + "; in AB 2018 lexicon"
        return word, None

    def convert(self, text):
        """Return {"text": converted, "changes": [{from, to, reason}], "suggestions": [barbarismo notes]}."""
        changes, suggestions, out, last = [], [], [], 0
        protected = [(m.start(), m.end()) for r in self.rulings if r["ruling"] == "keep" for m in r["regex"].finditer(text)]
        for m in _WORD.finditer(text):
            start, end = m.start(), m.end()
            while start < end and text[start] == "'":  # quotes around a word are not part of it
                start += 1
            while end > start and text[end - 1] == "'":
                end -= 1
            w = text[start:end]
            new, reason = w, None
            # single letters: only the conjunction "i", and never inside an abbreviation such as A.S.U. or "i."
            abbrev = len(w) == 1 and ((end < len(text) and text[end] == ".") or (start > 0 and text[start - 1] == "."))
            if len(w) > 1 and w.isupper():  # acronyms and all-caps abbreviations (DVG, KIA, ASU) stay
                abbrev = True
            keep = any(start < pe and ps < end for ps, pe in protected)
            if w and not keep and not abbrev and (len(w) > 1 or w.lower() == "i"):
                new, reason = self.convert_word(w)
            out.append(text[last:start] + new)
            last = end
            if reason:
                changes.append({"from": w, "to": new, "reason": reason})
            b = self.barbarismos.get(new.lower())
            if b:
                suggestions.append({"word": new, "use": b["right"], "reason": b["reason"]})
        out.append(text[last:])
        return {"text": "".join(out), "changes": changes, "suggestions": suggestions}


_converter = None


def to_aruban(text):
    """Convert Curaçao/Bonaire spelling to Aruban spelling (shared converter, loaded on first call)."""
    global _converter
    _converter = _converter or SpellingConverter()
    return _converter.convert(text)["text"]


class Lexicon:
    """English <-> Aruban Papiamento word lookup over data/processed/aruba_lexicon.tsv (glosses are machine drafts)."""

    def __init__(self, path=LEXICON):
        self.pairs = []
        if Path(path).exists():
            with open(path, encoding="utf-8") as f:
                self.pairs = [(r[0], r[1]) for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) == 2]

    def lookup(self, word, limit=25):
        """Exact matches first (either language, case/accent-insensitive), then prefix matches."""
        q = strip_accents(word.strip().lower())
        if not q:
            return []
        exact, prefix = [], []
        for eng, pap in self.pairs:
            e, p = strip_accents(eng.lower()), strip_accents(pap.lower())
            if q in (e, p):
                exact.append((eng, pap))
            elif e.startswith(q) or p.startswith(q):
                prefix.append((eng, pap))
        seen, out = set(), []
        for pair in exact + sorted(prefix, key=lambda x: (len(x[0]), x)):
            if pair not in seen:
                seen.add(pair)
                out.append({"english": pair[0], "papiamento": pair[1], "match": "exact" if pair in exact else "prefix"})
        return out[:limit]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("spell").add_argument("text")
    sub.add_parser("lookup").add_argument("word")
    args = ap.parse_args()
    if args.cmd == "spell":
        res = SpellingConverter().convert(args.text)
        print(res["text"])
        for c in res["changes"]:
            print(f"  {c['from']} -> {c['to']}  ({c['reason']})")
        for s in res["suggestions"]:
            print(f"  note: {s['word']}: use {', '.join(s['use'])} ({s['reason']})")
    else:
        for r in Lexicon().lookup(args.word):
            print(f"{r['english']}\t{r['papiamento']}\t{r['match']}")


if __name__ == "__main__":
    main()
