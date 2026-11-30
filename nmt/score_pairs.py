"""Score eng<TAB>pap pairs with an NLLB model and keep the most plausible ones.

Dual conditional cross-entropy filtering (Junczys-Dowmunt 2018): for each pair, compute the
per-token loss of pap->eng and eng->pap. A good pair has low loss in both directions and
similar loss in each. score = max(h1, h2) + |h1 - h2|; lower is better.

Usage: python nmt/score_pairs.py --inp data/processed/stage1_raw.tsv --out data/processed/stage1.tsv --keep 200000
"""
import argparse
import csv

import torch
import time

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.models.m2m_100.modeling_m2m_100 import shift_tokens_right

LANG = {"eng": "eng_Latn", "pap": "pap_Latn"}


@torch.inference_mode()
def losses(model, tok, src, tgt, sl, tl):
    """Per-token NLL of tgt given src. Projects to the 256k vocab only for real target tokens and in
    chunks: materialising full [batch, len, vocab] float logits uses GBs and spills on an 8 GB GPU."""
    tok.src_lang, tok.tgt_lang = LANG[sl], LANG[tl]
    b = tok(src, text_target=tgt, return_tensors="pt", padding=True, truncation=True, max_length=128).to(model.device)
    labels = b.pop("labels")
    dec_in = shift_tokens_right(labels, tok.pad_token_id, model.config.decoder_start_token_id)
    hidden = model.model(**b, decoder_input_ids=dec_in).last_hidden_state
    mask = labels != tok.pad_token_id
    h, y = hidden[mask], labels[mask]
    nll = torch.cat([
        torch.nn.functional.cross_entropy(model.lm_head(h[i : i + 512]).float(), y[i : i + 512], reduction="none")
        for i in range(0, len(y), 512)
    ])
    rows = torch.arange(len(labels), device=labels.device).unsqueeze(1).expand_as(labels)[mask]
    tot = torch.zeros(len(labels), device=nll.device).index_add_(0, rows, nll)
    return (tot / mask.sum(1)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    with open(args.inp, encoding="utf-8") as f:
        rows = [r for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) == 2]

    # sort by length so batches pad little; restore order via index
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    scores = [0.0] * len(rows)
    t0 = time.time()
    for n in range(0, len(order), args.batch):
        idx = order[n : n + args.batch]
        eng, pap = [rows[i][0] for i in idx], [rows[i][1] for i in idx]
        h1, h2 = losses(model, tok, pap, eng, "pap", "eng"), losses(model, tok, eng, pap, "eng", "pap")
        for i, a, b in zip(idx, h1, h2):
            scores[i] = max(a, b) + abs(a - b)
        if n // args.batch % 500 == 0:
            print(f"{n}/{len(rows)}  {n / max(time.time() - t0, 1e-6):.0f} pairs/s", flush=True)

    ranked = sorted(range(len(rows)), key=scores.__getitem__)
    best = ranked[: args.keep]
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(f"{rows[i][0]}\t{rows[i][1]}\n" for i in best)
    with open(args.out + ".scores", "w", encoding="utf-8") as f:
        f.writelines(f"{scores[i]:.4f}\t{rows[i][0]}\t{rows[i][1]}\n" for i in ranked)  # all rows, best first
    print(f"kept {len(best)} of {len(rows)}; score cutoff {scores[best[-1]]:.3f}")


if __name__ == "__main__":
    main()
