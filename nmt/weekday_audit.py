"""Count which Papiamento weekday each English weekday is paired with in a TSV (eng<TAB>pap...).
Usage: python nmt/weekday_audit.py data/processed/stage1.tsv [--fix out.tsv]
--fix drops rows whose English names exactly one weekday and whose Papiamento side names a different one."""
import re
import sys
import unicodedata
from collections import Counter, defaultdict

EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
# Curaçao (dja-/dia- spellings) and Aruban forms; matched after accent stripping, case-insensitive
PAP = {
    "Monday": r"d[ji]aluna", "Tuesday": r"d[ji]amars", "Wednesday": r"d[ji]ara(?:n)?son",
    "Thursday": r"d[ji]a(?:weps|huebs)", "Friday": r"d[ji]abi[e]rn[ae]", "Saturday": r"d[ji]asabra",
    "Sunday": r"d[ji]ad[ou]ming[ou]",
}


def strip(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn").lower()


def days(text, table):
    return {d for d, p in table.items() if re.search(rf"\b{p}\b", text)}


def bad_weekday(eng, pap):
    """English names exactly one weekday and the Papiamento side names a different one or none."""
    de = {d for d in EN if re.search(rf"\b{d.lower()}s?\b", eng.lower())}
    return len(de) == 1 and not (de & days(strip(pap), PAP))


def main():
    path = sys.argv[1]
    fix = sys.argv[sys.argv.index("--fix") + 1] if "--fix" in sys.argv else None
    en_pat = {d: d.lower() for d in EN}
    pairs, bad = defaultdict(Counter), 0
    out = open(fix, "w", encoding="utf-8") if fix else None
    for line in open(path, encoding="utf-8"):
        cols = line.rstrip("\n").split("\t")
        e, p = cols[0].lower(), strip(cols[1])
        de = {d for d in EN if re.search(rf"\b{en_pat[d]}s?\b", e)}
        dp = days(p, PAP)
        mismatch = bool(len(de) == 1 and dp and not (de & dp))
        for d in de if len(de) == 1 else ():
            pairs[d][", ".join(sorted(dp)) or "(none)"] += 1
        bad += mismatch
        if out and not mismatch:
            out.write(line)
    for d in EN:
        tot = sum(pairs[d].values())
        right = pairs[d].get(d, 0)
        print(f"{d:9s} n={tot:4d} correct={right:4d} ({100*right/max(tot,1):.0f}%)  " +
              ", ".join(f"{k}:{v}" for k, v in pairs[d].most_common(5)))
    print(f"rows with English naming one weekday but Papiamento naming a different one: {bad}")


if __name__ == "__main__":
    main()
