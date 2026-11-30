"""Score an NLLB checkpoint on a tab-separated eng<TAB>pap test file, both directions.

Usage: python nmt/evaluate.py --model facebook/nllb-200-distilled-600M --data data/splits/test.tsv
"""
import argparse
import csv
import json
import re
import unicodedata

import sacrebleu
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

LANG = {"eng": "eng_Latn", "pap": "pap_Latn"}


def load_pairs(path):
    with open(path, encoding="utf-8") as f:
        return [(r[0], r[1]) for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) == 2]


@torch.inference_mode()
def translate(model, tok, sentences, src, tgt, batch_size=32, beams=4):
    tok.src_lang = LANG[src]
    out = []
    for i in range(0, len(sentences), batch_size):
        batch = tok(sentences[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        gen = model.generate(**batch, forced_bos_token_id=tok.convert_tokens_to_ids(LANG[tgt]), num_beams=beams, max_length=256)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def norm(t):
    """Lowercase, drop punctuation, collapse spaces: so "The Barbe." matches "the barbe"."""
    t = "".join(" " if unicodedata.category(c).startswith("P") else c for c in t.lower())
    return re.sub(r"\s+", " ", t).strip()


def scores(hyps, refs):
    nh, nr = [norm(h) for h in hyps], [norm(r) for r in refs]
    return {
        "n": len(refs),
        "bleu": sacrebleu.corpus_bleu(hyps, [refs]).score,
        "chrf": sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score,
        "bleu_norm": sacrebleu.corpus_bleu(nh, [nr]).score,
        "chrf_norm": sacrebleu.corpus_chrf(nh, [nr], word_order=2).score,
        "exact_norm": 100 * sum(a == b for a, b in zip(nh, nr)) / max(len(refs), 1),
    }


def fmt(d):
    return (f"n={d['n']}  BLEU={d['bleu']:.1f}  chrF++={d['chrf']:.1f}  | norm: BLEU={d['bleu_norm']:.1f}"
            f"  chrF++={d['chrf_norm']:.1f}  exact={d['exact_norm']:.1f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    p.add_argument("--data", default="data/splits/test.tsv")
    p.add_argument("--show", type=int, default=5)
    p.add_argument("--json", help="append a JSON line with all metrics to this file")
    p.add_argument("--name", default=None, help="label for the --json record")
    p.add_argument("--hyps_out", help="write src<TAB>ref<TAB>hyp per direction to <hyps_out>.<src>2<tgt>.tsv")
    p.add_argument("--directions", default="pap2eng,eng2pap")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    pairs = load_pairs(args.data)
    eng, pap = [e for e, _ in pairs], [p for _, p in pairs]

    record = {"model": args.name or args.model, "data": args.data}
    short = [len(e.split()) <= 3 for e in eng]  # split by English word count
    for src, tgt, sources, refs in (("pap", "eng", pap, eng), ("eng", "pap", eng, pap)):
        if f"{src}2{tgt}" not in args.directions.split(","):
            continue
        hyps = translate(model, tok, sources, src, tgt)
        if args.hyps_out:
            with open(f"{args.hyps_out}.{src}2{tgt}.tsv", "w", encoding="utf-8") as f:
                f.writelines(f"{a}\t{b}\t{c}\n" for a, b, c in zip(sources, refs, hyps))
        d = f"{src}->{tgt}"
        record[d] = scores(hyps, refs)
        print(f"\n{d}  {fmt(record[d])}")
        for label, keep in (("<=3 words", True), (">3 words", False)):
            sel = [i for i, k in enumerate(short) if k == keep]
            if sel and len(sel) < len(short):
                record[f"{d} {label}"] = scores([hyps[i] for i in sel], [refs[i] for i in sel])
                print(f"  {label:9s} {fmt(record[f'{d} {label}'])}")
        for s_, r, h in list(zip(sources, refs, hyps))[: args.show]:
            print(f"  SRC: {s_}\n  REF: {r}\n  HYP: {h}\n")
    if args.json:
        with open(args.json, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
