"""Round-3 probes for eng->pap: weekdays, numbers 20-99, questions/requests. No gold translation needed for the
weekday and number checks: the output must contain the right Aruban weekday / number word.

  python nmt/probe_r3.py --model checkpoints/round3_en2pap/final --name r3_best [--json out.jsonl]

None of these sentences are in the training mixes (checked against round3_*.tsv at start-up).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "nmt"))
from education import SpellingConverter  # noqa: E402
from weekday_audit import PAP, days, strip  # noqa: E402

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_FRAMES = [
    "My sister arrives on {D}.", "On {D} the shops close early.", "We play football every {D}.",
    "The results will be announced on {D}.", "Can we meet on {D}?", "The prime minister spoke on {D} night.",
    "On {D} morning there was a lot of traffic.",
]
NUM = {"twenty": "binti", "thirty": "trinta", "forty": "cuarenta", "fifty": "cincuenta", "sixty": "sesenta",
       "seventy": "setenta", "eighty": "ochenta", "ninety": "nobenta", "twenty-nine": "bintinuebe",
       "thirty-four": "trinticuater", "forty-six": "cuarentiseis", "fifty-eight": "cincuentiocho",
       "sixty-three": "sesentitres", "seventy-one": "setentiun", "eighty-five": "ochenticinco",
       "ninety-nine": "nobentinuebe"}
NUM_FRAMES = ["The house cost {N} thousand florin.", "{N} people came to the meeting.",
              "She read {N} books last year."]
FREE = [  # questions and requests: printed for reading, no automatic score
    "Could you close the door, please?", "Where is the nearest pharmacy?", "What time does the bank open?",
    "Why didn't you call me yesterday?", "Can I pay with a card?", "Who is your teacher this year?",
    "Would you like some coffee?", "How do I get to the airport?", "Please speak a little slower.",
    "Did you finish your homework?", "Can you help me carry these bags?", "How much does the bus cost?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--json")
    args = ap.parse_args()

    train = set()
    for f in ("round3_en2pap.tsv", "round3_pap2en.tsv"):
        p = ROOT / "data/processed" / f
        if p.exists():
            train |= {l.split("\t", 1)[0].lower() for l in open(p, encoding="utf-8")}
    day_items = [(fr.format(D=d), d) for fr in DAY_FRAMES for d in DAYS]
    num_items = [((fr.format(N=n)[0].upper() + fr.format(N=n)[1:]), w) for fr in NUM_FRAMES for n, w in NUM.items()]
    leaked = [s for s, _ in day_items + num_items if s.lower() in train] + [s for s in FREE if s.lower() in train]
    if leaked:
        print("WARNING: probe sentences found in training:", leaked)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=torch.bfloat16 if dev == "cuda" else None).to(dev).eval()
    bos = tok.convert_tokens_to_ids("pap_Latn")
    conv = SpellingConverter().convert

    def tr(sents):
        out = []
        for i in range(0, len(sents), 32):
            b = tok(sents[i:i + 32], return_tensors="pt", padding=True).to(dev)
            with torch.inference_mode():
                g = model.generate(**b, forced_bos_token_id=bos, num_beams=4, max_length=128)
            out += [conv(t)["text"] for t in tok.batch_decode(g, skip_special_tokens=True)]
        return out

    dh = tr([s for s, _ in day_items])
    day_ok = sum(d in days(strip(h), PAP) and len(days(strip(h), PAP)) == 1 for (_, d), h in zip(day_items, dh))
    nh = tr([s for s, _ in num_items])
    num_ok = sum(bool(re.search(rf"\b{w}\b", strip(h))) for (_, w), h in zip(num_items, nh))
    fh = tr(FREE)
    res = {"name": args.name, "weekday_acc": round(day_ok / len(day_items), 3), "number_acc": round(num_ok / len(num_items), 3),
           "n_weekday": len(day_items), "n_number": len(num_items)}
    print(json.dumps(res))
    bad_days = [(s, h) for (s, d), h in zip(day_items, dh) if not (d in days(strip(h), PAP) and len(days(strip(h), PAP)) == 1)]
    bad_nums = [(s, h) for (s, w), h in zip(num_items, nh) if not re.search(rf"\b{w}\b", strip(h))]
    for title, rows in (("weekday misses", bad_days[:8]), ("number misses", bad_nums[:8]), ("questions", list(zip(FREE, fh)))):
        print(f"-- {title}")
        for s, h in rows:
            print(f"  {s}  =>  {h}")
    if args.json:
        with open(args.json, "a", encoding="utf-8") as f:
            f.write(json.dumps({**res, "questions": dict(zip(FREE, fh))}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
