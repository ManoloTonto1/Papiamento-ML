"""Build the round-3 training mixes on the release-clean base (no QED, no 2022 own pairs).

Writes (all local only; they contain third-party text):
  data/processed/round3_en2pap.tsv   for the eng->pap model (start from checkpoints/release_en2pap/final_epoch1)
  data/processed/round3_pap2en.tsv   for the pap->eng model (start from checkpoints/release_pap2en/final)
  data/processed/round3_templates.tsv  the generated weekday / number / "ago" templates (also used for eval spot checks)
  data/splits/dev_r3.tsv             dev set for checkpoint selection: 81 everyday validation pairs + 100 FLORES dev

Columns: eng, pap, source. train.py --eng2pap_only bt uses the "bt" rows (synthetic English) for eng->pap only.

Held out from every mix: the 81 validation + 81 test everyday sentences (by id and by English text), the 25-row
calnum check, the native-speaker corrections, and FLORES.
"""
import argparse
import csv
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data/processed"
sys.path.insert(0, str(ROOT / "nmt"))


def read_tsv(path, header=False):
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]
    return rows[1:] if header else rows


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


# ---------------------------------------------------------------- templates
DAYS = [("Monday", "dialuna"), ("Tuesday", "diamars"), ("Wednesday", "diaranson"), ("Thursday", "diahuebs"),
        ("Friday", "diabierna"), ("Saturday", "diasabra"), ("Sunday", "diadomingo")]
# (English, Papiamento) frames; {E}/{P} = weekday. Day at the start and at the end, past / present / future.
DAY_FRAMES = [
    ("On {E} the minister visited the school.", "Riba {P} e minister a bishita e scol."),
    ("The minister visited the school on {E}.", "E minister a bishita e scol riba {P}."),
    ("On {E} we will go to the beach.", "Riba {P} nos lo bay playa."),
    ("We will go to the beach on {E}.", "Nos lo bay playa riba {P}."),
    ("The office is closed on {E}.", "E oficina ta cera riba {P}."),
    ("On {E} the office is closed.", "Riba {P} e oficina ta cera."),
    ("I work on {E}.", "Mi ta traha riba {P}."),
    ("Every {E} she visits her mother.", "Tur {P} e ta bishita su mama."),
    ("The meeting was on {E}.", "E reunion tabata riba {P}."),
    ("The meeting will be on {E}.", "E reunion lo ta riba {P}."),
    ("Is the bank open on {E}?", "E banco ta habri riba {P}?"),
    ("What are you doing on {E}?", "Kico bo ta haci riba {P}?"),
    ("On {E} morning I go to work.", "{P} mainta mi ta bay traha."),
    ("I have an exam on {E} afternoon.", "Mi tin un examen {P} atardi."),
    ("Last {E} I went to the doctor.", "{P} pasa mi a bay dokter."),
    ("The party is on {E} evening.", "E fiesta ta {P} anochi."),
    ("Today is {E}.", "Awe ta {P}."),
    ("Yesterday was {E}.", "Ayera tabata {P}."),
    ("Tomorrow is {E}.", "Mañan ta {P}."),
    ("The school opens again on {E}.", "E scol ta habri atrobe riba {P}."),
]
NUM_FRAMES = [
    ("{E} days ago I went to my grandmother's house.", "{P} dia pasa mi a bay cas di mi wela."),
    ("{E} years ago we moved to Oranjestad.", "{P} aña pasa nos a muda pa Oranjestad."),
    ("The school was built {E} years ago.", "E scol a wordo construi {P} aña pasa."),
    ("I waited {E} minutes for the bus.", "Mi a warda {P} minuut pa e bus."),
    ("My grandmother is {E} years old.", "Mi wela tin {P} aña."),
    ("There are {E} students in the class.", "Tin {P} studiante den e klas."),
    ("The trip takes {E} days.", "E biahe ta tuma {P} dia."),
    ("We have {E} weeks of vacation.", "Nos tin {P} siman di vakantie."),
]


def number_words(lex):
    """English number word -> Aruban form, for 20..99, taken only from the AB 2018 lexicon."""
    units = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    tens = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    out = {}
    for t in tens:
        for u in units:
            e = t if not u else f"{t}-{u}"
            if e in lex:
                out[e] = lex[e]
    return out


def templates(lex):
    rows = []
    for fe, fp in DAY_FRAMES:
        for e, p in DAYS:
            pap = fp.format(P=p)
            rows.append((fe.format(E=e), pap[0].upper() + pap[1:], "tmpl_day"))
    nums = number_words(lex)
    for i, (e, p) in enumerate(sorted(nums.items())):
        for j, (fe, fp) in enumerate(NUM_FRAMES):
            if (i + j) % 3 == 0:  # each number in about a third of the frames: ~190 rows, every frame covered
                eng = fe.format(E=e)
                pap = fp.format(P=p)
                rows.append((eng[0].upper() + eng[1:], pap[0].upper() + pap[1:], "tmpl_num"))
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bt_n", type=int, default=90_000)
    ap.add_argument("--aruba_n", type=int, default=3_000, help="rows sampled from stage_aruba.tsv")
    ap.add_argument("--claude_x", type=int, default=2, help="repeat Claude pairs")
    ap.add_argument("--questions_x", type=int, default=4, help="repeat the question/request batches (21-23)")
    ap.add_argument("--tmpl_x", type=int, default=2, help="repeat templates")
    args = ap.parse_args()
    rng = random.Random(20261201)
    from education import SpellingConverter
    conv = SpellingConverter().convert

    # held-out English (normalised)
    held_ids, held_eng = set(), set()
    for split in ("validation", "test"):
        for r in read_tsv(ROOT / f"hf/dataset/data/everyday_sentences_{split}.tsv", header=True):
            held_ids.add(r[0]); held_eng.add(norm(r[1]))
    for r in read_tsv(P / "round2/calnum_check2.tsv"):
        held_eng.add(norm(r[0]))
    for r in read_tsv(ROOT / "data/rulings/native_corrections.tsv", header=True):
        held_eng.add(norm(r[0])); held_eng.add(norm(r[2]))  # the pap->eng correction has pap in col 0
    for name in ("flores_dev", "flores_devtest"):
        for r in read_tsv(ROOT / f"data/splits/{name}.tsv"):
            held_eng.add(norm(r[0]))

    lex = {}
    for e, p, *_ in read_tsv(ROOT / "hf/dataset/data/aruba_lexicon.tsv", header=True):
        lex.setdefault(e, p)

    # Claude pairs
    claude, questions = [], []
    for f in sorted((ROOT / "data/claude_pairs").glob("batch_*.tsv")):
        for r in read_tsv(f, header=True):
            if len(r) < 3 or r[0] in held_ids or norm(r[1]) in held_eng:
                continue
            row = (r[1], r[2], "claude_q" if int(f.stem.split("_")[1]) >= 21 else f"claude_{r[3]}")
            (questions if row[2] == "claude_q" else claude).append(row)

    tmpl = [t for t in templates(lex) if norm(t[0]) not in held_eng]
    with open(P / "round3_templates.tsv", "w", encoding="utf-8") as f:
        f.writelines("\t".join(r) + "\n" for r in tmpl)

    # release replay: mined (Aruban-converted) sample + numbers/calendar used for release_en2pap
    rel = [tuple(r[:3]) for r in read_tsv(P / "release_en2pap.tsv") if len(r) >= 3]
    replay = [r for r in rel if r[2] in ("stage1_aw", "numbers", "calendar") and norm(r[0]) not in held_eng]

    # clean stage 2 (no own pairs), converted to Aruban spelling for the eng->pap target
    stage2 = [(r[0], r[1]) for r in read_tsv(P / "stage2.tsv") if len(r) >= 2 and norm(r[0]) not in held_eng]
    stage2_aw = [(e, conv(p)["text"], "stage2_aw") for e, p in stage2]
    gov = [(r[0], r[1], "gov_en") for r in read_tsv(P / "gobierno_pap_en.tsv") if len(r) >= 2]
    aruba = [(r[0], r[1], "stage_aruba") for r in read_tsv(P / "stage_aruba.tsv") if len(r) >= 2
             and norm(r[0]) not in held_eng]
    aruba = rng.sample(aruba, min(args.aruba_n, len(aruba)))

    # tagged back-translation, eng->pap only (same filter as build_round3.py)
    from build_round3 import bad
    bt = [(f"<bt> {e}", p, "bt") for e, p, *_ in read_tsv(P / "bt/bt_pairs.tsv") if not bad(e, p)]
    bt = rng.sample(bt, min(args.bt_n, len(bt)))

    en2pap = (replay + stage2_aw + gov + aruba + claude * args.claude_x + questions * args.questions_x
              + tmpl * args.tmpl_x + bt)
    # pap->eng model: no back-translated targets; mined replay from the original stage-1 spelling too
    stage1 = [(r[0], r[1], "stage1") for r in read_tsv(P / "stage1.tsv") if len(r) >= 2 and norm(r[0]) not in held_eng]
    stage1 = rng.sample(stage1, min(20_000, len(stage1)))
    pap2en = (stage1 + [(e, p, "stage2") for e, p in stage2] + gov + claude * args.claude_x
              + questions * args.questions_x + tmpl * args.tmpl_x)

    for name, rows in (("round3_en2pap.tsv", en2pap), ("round3_pap2en.tsv", pap2en)):
        rows = [r for r in rows if r[0].strip() and r[1].strip() and "\t" not in r[0] + r[1]]
        rng.shuffle(rows)
        with open(P / name, "w", encoding="utf-8") as f:
            f.writelines("\t".join(r) + "\n" for r in rows)
        c = Counter(r[2] for r in rows)
        ex = sum(1 if s == "bt" else 2 for s in (r[2] for r in rows))
        print(f"{name}: {len(rows)} rows, {ex} training examples; {dict(c.most_common())}")

    # dev for checkpoint selection
    dev = [(r[1], r[2]) for r in read_tsv(ROOT / "hf/dataset/data/everyday_sentences_validation.tsv", header=True)]
    dev += [tuple(r[:2]) for r in read_tsv(ROOT / "data/splits/flores_dev.tsv")[:100]]
    with open(ROOT / "data/splits/dev_r3.tsv", "w", encoding="utf-8") as f:
        f.writelines("\t".join(r) + "\n" for r in dev)
    print(f"dev_r3.tsv: {len(dev)} rows; templates: {len(tmpl)}; claude {len(claude)}, questions {len(questions)}")


if __name__ == "__main__":
    main()
