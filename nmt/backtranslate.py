"""Back-translation data for round 3: Aruban monolingual Papiamento -> synthetic English.

  select     filter data/mono/pap_aw.txt (+ .meta.tsv sources), sample --n lines with per-source caps
             -> data/processed/bt/mono_sample.tsv (source<TAB>pap)
  translate  pap->eng with a seq2seq checkpoint (beam 2, bf16, length-sorted batches); resumable
             -> data/processed/bt/bt_pairs.tsv (eng<TAB>pap<TAB>source), progress in bt/translate.log

Filters (select): 5-60 words; GlotLID top label pap_Latn with p >= --min_p; exact dedupe after lowercasing and
whitespace normalisation; drop any line equal to a dev/test/FLORES Papiamento or English side.
The output contains text from a copyrighted local news site: local/app use only, never publish.
"""
import argparse
import csv
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MONO, OUT = ROOT / "data/mono", ROOT / "data/processed/bt"
LANG = {"eng": "eng_Latn", "pap": "pap_Latn"}


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def heldout():
    out = set()
    for name in ("dev", "test", "flores_dev", "flores_devtest"):
        with open(ROOT / f"data/splits/{name}.tsv", encoding="utf-8") as f:
            for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                out.update(norm(x) for x in r[:2])
    return out


def select(args):
    import fasttext
    from huggingface_hub import hf_hub_download

    lid = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model.bin"))
    held, seen = heldout(), set()
    by_src, drops = defaultdict(list), Counter()
    with open(MONO / "pap_aw.txt", encoding="utf-8") as ft, open(MONO / "pap_aw.meta.tsv", encoding="utf-8") as fm:
        for line, meta in zip(ft, fm):
            s, src = line.strip(), meta.split("\t")[0].split("/")[0]
            if not 5 <= len(s.split()) <= 60:
                drops["length"] += 1
                continue
            k = norm(s)
            if k in seen:
                drops["duplicate"] += 1
                continue
            seen.add(k)
            if k in held:
                drops["heldout"] += 1
                continue
            # low-level call: fasttext's numpy wrapper breaks under NumPy 2
            (p, label), = lid.f.predict(s.replace("\n", " ") + "\n", 1, 0.0, "strict")
            if label != "__label__pap_Latn" or p < args.min_p:
                drops["glotlid"] += 1
                continue
            by_src[src].append(s)
    print("kept per source:", {k: len(v) for k, v in by_src.items()}, "drops:", dict(drops))
    rng = random.Random(0)
    caps = dict(x.split("=") for x in args.caps.split(","))  # e.g. news_24ora=0.55
    sample = []
    fixed = {src: min(len(v), int(float(caps[src]) * args.n)) for src, v in by_src.items() if src in caps}
    for src, k in fixed.items():
        sample += [(src, s) for s in rng.sample(by_src[src], k)]
    rest = [(src, s) for src, v in by_src.items() if src not in caps for s in v]
    sample += rng.sample(rest, min(len(rest), args.n - len(sample)))
    rng.shuffle(sample)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "mono_sample.tsv", "w", encoding="utf-8") as f:
        f.writelines(f"{src}\t{s}\n" for src, s in sample)
    print("sample:", len(sample), dict(Counter(src for src, _ in sample)))


def translate(args):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    rows = [l.rstrip("\n").split("\t") for l in open(OUT / "mono_sample.tsv", encoding="utf-8")]
    rows = rows[: args.limit] if args.limit else rows
    out_path = OUT / (args.out or "bt_pairs.tsv")
    done = {l.split("\t")[1] for l in open(out_path, encoding="utf-8")} if out_path.exists() else set()
    todo = sorted((r for r in rows if r[1] not in done), key=lambda r: len(r[1]))
    tok = AutoTokenizer.from_pretrained(args.model, src_lang=LANG["pap"])
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    bos = tok.convert_tokens_to_ids(LANG["eng"])
    log = open(OUT / "translate.log", "a", encoding="utf-8")
    t0, n = time.time(), 0
    with open(out_path, "a", encoding="utf-8") as f, torch.inference_mode():
        i = 0
        while i < len(todo):
            # token-budget batches: long sentences get smaller batches
            width = max(8, len(tok(todo[min(i + args.batch, len(todo)) - 1][1])["input_ids"]))
            bs = max(8, min(args.batch, args.tokens // width))
            batch = todo[i : i + bs]
            enc = tok([r[1] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=200).to("cuda")
            gen = model.generate(**enc, forced_bos_token_id=bos, num_beams=args.beams, max_new_tokens=int(width * 1.6) + 10)
            for (src, pap), eng in zip(batch, tok.batch_decode(gen, skip_special_tokens=True)):
                f.write(f"{eng.strip()}\t{pap}\t{src}\n")
            f.flush()
            i += bs
            n += len(batch)
            if n // 2000 != (n - len(batch)) // 2000 or i >= len(todo):
                rate = n / (time.time() - t0)
                msg = f"{time.strftime('%H:%M:%S')} {len(done) + n}/{len(rows)} {rate:.1f} sent/s ETA {(len(todo) - n) / rate / 3600:.2f} h"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--n", type=int, default=300_000)
    s.add_argument("--min_p", type=float, default=0.5)
    s.add_argument("--caps", default="news_24ora=0.55")
    t = sub.add_parser("translate")
    t.add_argument("--model", default=str(ROOT / "checkpoints/mvp_translator"))
    t.add_argument("--beams", type=int, default=2)
    t.add_argument("--batch", type=int, default=96)
    t.add_argument("--tokens", type=int, default=6000, help="max source tokens per batch")
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--out", default=None)
    args = ap.parse_args()
    {"select": select, "translate": translate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
