"""Build data/processed/stage3_extra.tsv (eng<TAB>pap<TAB>source) for the next fine-tuning round.

Sources (each optional except the first):
  calendar/numbers  AB 2018 forms from data/raw/arubagov33/{calendar,numbers}.jsonl in short contexts.
                    Only the file's main `pap` form is used as a target (no alts) so eng->pap stays
                    unambiguous; carrier words (riba, tur, awe ta, den, di, dia, aña, e) are all in AB 2018.
  gobierno          data/processed/gobierno_pap_en.tsv (pap-data), length-ratio filtered, deduped.
  own_corrected     data/processed/own_pairs_corrected.tsv (eng<TAB>pap), the user's spelling-reviewed
                    pairs, once pap-data's review sheet is done. Skipped if missing.
Every row whose eng or pap side equals a dev/test item (case-insensitive) is dropped to avoid leakage.
train.py turns each row into both directions. Re-run whenever an input changes.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data/raw/arubagov33"
OUT = ROOT / "data/processed/stage3_extra.tsv"
GOB = ROOT / "data/processed/gobierno_pap_en.tsv"
OWN = ROOT / "data/processed/own_pairs_corrected.tsv"


def jl(name):
    return [json.loads(l) for l in open(RAW / f"{name}.jsonl", encoding="utf-8")]


def calendar_rows():
    rows = []
    for r in jl("calendar"):
        en, pap = r["en"][0], r["pap"]
        if r["kind"] == "day":
            rows += [(en, pap), (f"on {en}", f"riba {pap}"), (f"every {en}", f"tur {pap}"),
                     (f"last {en}", f"{pap} pasa"), (f"Today is {en}.", f"Awe ta {pap}.")]
        elif r["kind"] == "month":
            rows += [(en, pap), (f"in {en}", f"den {pap}")]
            rows += [(f"{d} {en}", f"{d} di {pap}") for d in (1, 15, 28)]
            rows += [(f"{en} {d}, 2024", f"{d} di {pap} 2024") for d in (3, 21)]
        else:  # holiday: proper name, keep as given
            rows += [(e, pap) for e in r["en"]]
    return rows


def plural(en, n):
    return f"{en} {'day' if n == 1 else 'days'}", f"{en} {'year' if n == 1 else 'years'}"


def number_rows():
    rows = []
    for r in jl("numbers"):
        en = [e for e in r["en"] if "(" not in e]
        if not en:
            continue
        en, pap, kind, val = en[0], r["pap"], r["kind"], r["value"]
        if kind in ("cardinal", "rule-example"):
            rows.append((en, pap))
            rows.append((val, pap)) if val.isdigit() and int(val) > 10 else None
            if val.isdigit() and 0 < int(val) <= 100:
                n = int(val)
                d, y = plural(en, n)
                rows += [(d, f"{pap} dia"), (y, f"{pap} aña")]
                if n > 1:
                    rows.append((f"{n} days", f"{n} dia"))
        elif kind == "ordinal":
            rows.append((en, pap))
            if pap == "prome":
                rows.append(("the first day", "e prome dia"))
            elif pap.startswith("e di "):
                rows.append((f"the {en} day", f"{pap} dia"))
        elif kind == "time":
            en_t = en
            if pap[0].isdigit():  # numeral forms ("7 or", "12 or y mey", "11.30 or"): mirror the digits
                v = val.replace(".", ":")
                en_t = f"{v[:-3]} o'clock" if v.endswith(":00") else v
            rows.append((en_t, pap))
        else:  # fraction, multiple
            rows.append((en, pap))
    return rows


def tsv(path):
    with open(path, encoding="utf-8") as f:
        return [(r[0].strip(), r[1].strip()) for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 2]


def gobierno_rows():
    if not GOB.exists():
        return []
    out = []
    for e, p in tsv(GOB):
        a, b = len(e.split()), len(p.split())
        if min(len(e), len(p)) >= 3 and e.lower() != p.lower() and max(a, b) <= 2 * min(a, b):
            out.append((e, p))
    return out


def main():
    heldout = set()
    for split in ("dev", "test"):
        for e, p in tsv(ROOT / f"data/splits/{split}.tsv"):
            heldout.update((e.lower(), p.lower()))
    sources = {"calendar": calendar_rows(), "numbers": number_rows(), "gobierno": gobierno_rows(),
               "own_corrected": tsv(OWN) if OWN.exists() else []}
    seen, rows, stats = set(), [], {}
    for src, pairs in sources.items():
        kept = leaked = 0
        for e, p in pairs:
            if e.lower() in heldout or p.lower() in heldout:
                leaked += 1
                continue
            if (e, p) in seen:
                continue
            seen.add((e, p))
            rows.append((e, p, src))
            kept += 1
        stats[src] = (len(pairs), kept, leaked)
    with open(OUT, "w", encoding="utf-8") as f:
        f.writelines(f"{e}\t{p}\t{s}\n" for e, p, s in rows)
    for src, (n, k, l) in stats.items():
        print(f"{src:14s} candidates={n:5d} kept={k:5d} dropped_as_dev/test_overlap={l}")
    print(f"total {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
