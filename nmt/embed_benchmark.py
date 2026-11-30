"""Benchmark sentence-embedding models for cross-lingual (pap<->eng) retrieval on FLORES-200 devtest.

Every Papiamento sentence is a query against all English sentences (and the reverse); top-1 accuracy is
the share whose nearest neighbour (cosine) is its own translation. Also reports parameters and encode speed.
FLORES pap is Curaçao spelling, so this measures cross-lingual alignment, not Aruban coverage.

Usage: python nmt/embed_benchmark.py [--models BAAI/bge-m3 intfloat/multilingual-e5-base sentence-transformers/LaBSE] [--device cpu]
"""
import argparse
import csv
import time
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
# Prefixes some models expect; for symmetric bitext retrieval both sides get the same one.
PREFIX = {"intfloat/multilingual-e5-base": "query: ", "intfloat/multilingual-e5-large": "query: "}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/splits/flores_devtest.tsv"))
    ap.add_argument("--models", nargs="+", default=["BAAI/bge-m3", "intfloat/multilingual-e5-base", "sentence-transformers/LaBSE"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    with open(args.data, encoding="utf-8") as f:
        pairs = [r for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) == 2]
    eng, pap = [e for e, _ in pairs], [p for _, p in pairs]
    rows = []
    for name in args.models:
        model = SentenceTransformer(name, device=args.device)
        if args.device.startswith("cuda"):
            model = model.to(torch.bfloat16)
        pre = PREFIX.get(name, "")
        t = time.time()
        e = model.encode([pre + s for s in eng], batch_size=32, normalize_embeddings=True, convert_to_tensor=True).float()
        p = model.encode([pre + s for s in pap], batch_size=32, normalize_embeddings=True, convert_to_tensor=True).float()
        secs = time.time() - t
        sim = p @ e.T
        gold = torch.arange(len(pairs), device=sim.device)
        p2e = (sim.argmax(1) == gold).float().mean().item()
        e2p = (sim.argmax(0) == gold).float().mean().item()
        params = sum(x.numel() for x in model.parameters()) / 1e6
        rows.append((name, p2e, e2p, params, model.get_sentence_embedding_dimension(), len(pairs) * 2 / secs))
        print(f"{name}: pap->eng {p2e:.3f}  eng->pap {e2p:.3f}", flush=True)
        del model
    print(f"\nFLORES-200 devtest, n={len(pairs)}, device={args.device}\n")
    print("| Model | pap→eng top-1 | eng→pap top-1 | Params (M) | Dim | Sentences/s |")
    print("|---|---|---|---|---|---|")
    for n, a, b, pm, d, sps in rows:
        print(f"| `{n}` | {a:.3f} | {b:.3f} | {pm:.0f} | {d} | {sps:.0f} |")


if __name__ == "__main__":
    main()
