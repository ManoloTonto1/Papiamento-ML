"""Turn the OCR text of old Aruban dictionaries into eng<TAB>pap word/phrase pairs.

Source: Dictionary English Papiamentu - Papiamentu English, E.A.L. Hassell, Lago Oil & Transport Co.,
San Nicolas, Aruba, 1953 (archive.org BNA-DIG-LAGO-DICTIONARY-1953, OCR in data/raw/dictionaries/).
Copyright status unclear (company publication with a named compiler, no licence on archive.org):
keep the output local, do not publish.

The dictionary uses the pre-1976 Aruban spelling (berguenza, companja, hanchu). Every Papiamento form is
checked against the official AB 2018 word list and, where possible, normalised with nmt/spelling_audit.py
(Curaçao->Aruban and old-spelling rules; only confident suggestions are applied).

Output: data/processed/lago1953_pairs.tsv with columns
  eng, pap_1953, pap_aruban, status (in_ab2018 | normalised | unknown), section (eng-pap | pap-eng)
and data/processed/lago1953_eng_pap.tsv: eng<TAB>pap_aruban for rows whose status is in_ab2018/normalised.

The Vocabulario Ortografico di Papiamento (Departamento di Enseñansa, 2009) has no translations; its words are
in data/raw/dictionaries/vocabulario_2009_words.txt and are a subset of AB 2018, so it adds no pairs.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "nmt"))
from spelling_audit import Auditor, TOKEN  # noqa: E402

SRC = ROOT / "data/raw/dictionaries/BNA-DIG-LAGO-DICTIONARY-1953.txt"
OUT = ROOT / "data/processed"
PRON = re.compile(r"\((?:[A-Za-z’'.]+-)+[A-Za-z’'.]*-?\)?|\([a-z]{2,8}\)|\((?:v|n|adj|adv|prep|conj)\.?\)", re.I)
SEP = re.compile(r"\s[-–—]\s|\s[-–—]$")


def entries(lines):
    """Yield (left, right) raw entries from a list of OCR lines."""
    cur = None
    buf = []
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if buf:  # hyphenated line break: "combina¬" + "tion"
            s = buf.pop() + s
        if re.search(r"\w[¬]$", s) or (re.search(r"[a-z]-$", s) and not s.endswith(" -")):
            buf.append(s[:-1])
            continue
        s = PRON.sub(" ", s)
        s = re.sub(r"\(\s*[A-Za-z]+-?\s*$", " ", s)  # pronunciation cut by a line break: "(toh-"
        s = re.sub(r"^\s*[a-z]+-?\)\s*", " ", s)      # ... and its tail on the next line: "say)"
        s = " ".join(s.split())
        if not s or re.fullmatch(r"[\d\W]+", s):
            continue
        m = SEP.search(" " + s + " ") if " - " in f" {s} " or s.endswith(" -") else None
        if m:
            if cur:
                yield cur
            left, _, right = re.split(r"\s[-–—](?:\s|$)", s, maxsplit=1)[0], None, None
            parts = re.split(r"\s[-–—](?:\s|$)", s, maxsplit=1)
            cur = [parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""]
        elif cur is not None:
            if len(s.split()) == 1 and s.islower() and cur[1]:
                # a lone word could be a running page header ("bright", "butcher"); keep only if it continues a list
                if not cur[1].endswith(","):
                    continue
            cur[1] = (cur[1] + " " + s).strip()
    if cur:
        yield cur


def clean_side(s):
    s = re.sub(r"[“”\"'’^*_|\\]", "", s)
    s = re.sub(r"\s+", " ", s).strip(" ,.;:")
    return s


def main():
    aud = Auditor()
    lines = SRC.read_text(encoding="utf-8").splitlines()
    split_at = next(i for i, l in enumerate(lines) if l.strip().startswith("Papiamentu-English Section"))
    start = next(i for i, l in enumerate(lines) if re.match(r"^about - ", l))
    rows, seen = [], set()
    for section, chunk in (("eng-pap", lines[start:split_at]), ("pap-eng", lines[split_at + 40:])):
        for left, right in entries(chunk):
            eng_s, pap_s = (left, right) if section == "eng-pap" else (right, left)
            for eng in re.split(r"[;,]\s*", clean_side(eng_s)):
                for pap in re.split(r"[;,]\s*", clean_side(pap_s)):
                    eng, pap = eng.strip(), pap.strip()
                    if not eng or not pap or len(pap.split()) > 8 or len(eng.split()) > 10:
                        continue
                    if not re.fullmatch(r"[A-Za-z][A-Za-z .'-]*", eng) or not re.fullmatch(r"[^\W\d_][^\d]*", pap):
                        continue
                    toks = TOKEN.findall(pap)
                    if not toks:
                        continue
                    new, ok_all, changed = [], True, False
                    for t in toks:
                        if aud.known(t):
                            new.append(t.lower())
                            continue
                        sug, _, conf = aud.suggest(t)
                        if sug and conf:
                            new.append(sug)
                            changed = True
                        else:
                            new.append(t.lower())
                            ok_all = False
                    pap_aw = " ".join(new)
                    status = "unknown" if not ok_all else ("normalised" if changed else "in_ab2018")
                    key = (eng.lower(), pap.lower())
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append((eng, pap, pap_aw, status, section))
    (OUT / "lago1953_pairs.tsv").write_text(
        "eng\tpap_1953\tpap_aruban\tstatus\tsection\n" + "".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    good = [(e, pa) for e, _, pa, st, _ in rows if st != "unknown"]
    (OUT / "lago1953_eng_pap.tsv").write_text("".join(f"{e}\t{p}\n" for e, p in dict.fromkeys(good)), encoding="utf-8")
    from collections import Counter
    print(f"{len(rows)} pairs; status {dict(Counter(r[3] for r in rows))}; section {dict(Counter(r[4] for r in rows))}")
    print(f"lago1953_eng_pap.tsv: {len(dict.fromkeys(good))} usable pairs")


if __name__ == "__main__":
    main()
