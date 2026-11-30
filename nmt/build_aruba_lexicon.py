"""eng<TAB>pap word pairs from the ARUBAGOV33/papiamento dataset (CC BY 4.0, Aruban spelling).

Reads data/raw/arubagov33/{words,closed_classes,numbers,calendar,names}.jsonl and writes
data/processed/aruba_lexicon.tsv, one row per (English gloss, Aruban form).
Note: most English glosses in words.jsonl are machine drafts (translated_by contains "machine"), status "draft".
Attribution: "Papiamento Open Data contributors, https://github.com/ARUBAGOV33/papiamento, CC BY 4.0".
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data/raw/arubagov33", ROOT / "data/processed/aruba_lexicon.tsv"
TABLES = {"words": "lemma", "closed_classes": "pap", "numbers": "pap", "calendar": "pap", "names": "name"}
PAREN = re.compile(r"\s*\([^)]*\)")


def clean_gloss(g):
    if g.strip().startswith("("):  # descriptions such as "(past tense marker)" are not translations
        return ""
    g = PAREN.sub("", g).strip(" ;,")
    return "" if not g or "\t" in g else g


def main():
    rows, seen = [], set()
    for table, key in TABLES.items():
        for line in (SRC / f"{table}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            pap = r[key].strip()
            for g in r.get("en", []):
                e = clean_gloss(g)
                if e and pap and (e.lower(), pap.lower()) not in seen:
                    seen.add((e.lower(), pap.lower()))
                    rows.append((e, pap))
    OUT.write_text("".join(f"{e}\t{p}\n" for e, p in rows), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(rows)} pairs ({len({p for _, p in rows})} distinct pap forms)")


if __name__ == "__main__":
    main()
