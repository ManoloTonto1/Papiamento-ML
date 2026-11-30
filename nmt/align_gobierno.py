"""Align the gobierno.aw Papiamento pages with their English and Dutch twins.

Input:  data/raw/gobierno_aw/pages.jsonl (from papiamento-web-scraper/gobierno_aw_scraper.py)
Output: data/processed/gobierno_pap_en.tsv (eng<TAB>pap) and data/processed/gobierno_pap_nl.tsv (nl<TAB>pap),
        plus .meta.tsv files with the page URL of each pair.

Method:
 1. Skip twins that are not really translated: language-ID every block (GlotLID); the twin must be at
    least 60 % (by words) in its own language, and the Papiamento page at least 50 % Papiamento.
 2. Align blocks (paragraphs, headings, list items) with a Gale-Church length-based dynamic program
    (beads 1-1, 1-0, 0-1, 2-1, 1-2), with a bonus when the numbers in both blocks match.
 3. Inside each 1-1 block pair, split sentences and align them the same way.
 4. Keep a pair when both sides are language-ID'd correctly, char-length ratio <= 2.2, the digit
    sequences match, the sides differ, 2-120 words; dedupe; drop pairs overlapping held-out sets.
 5. Semantic check: cosine similarity of mean-pooled NLLB-200-600M encoder states (CPU only), kept
    when >= --min-sim. The threshold is reported next to the similarity of random (shuffled) pairs.
"""
import argparse
import json
import math
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "nmt"))
from clean_mono import GLOTLID, held_out_keys, overlaps_held_out, sentences  # noqa: E402

SRC, OUT = ROOT / "data/raw/gobierno_aw/pages.jsonl", ROOT / "data/processed"
LANG = {"en": "eng_Latn", "nl": "nld_Latn"}
DIGITS = re.compile(r"\d+")


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def gc_cost(l1, l2, c=1.0, s2=6.8):
    if l1 == 0 and l2 == 0:
        return 0.0
    mean = (l1 + l2 / c) / 2
    delta = (l2 - l1 * c) / math.sqrt(max(mean, 1) * s2)
    p = 2 * (1 - norm_cdf(abs(delta)))
    return -math.log(max(p, 1e-12))


BEADS = {(1, 1): 0.0, (1, 0): 4.5, (0, 1): 4.5, (2, 1): 2.3, (1, 2): 2.3}


def align(a, b):
    """Return a list of (a_items, b_items) beads aligning lists of strings a and b."""
    n, m = len(a), len(b)
    INF = float("inf")
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if cost[i][j] == INF:
                continue
            for (di, dj), pen in BEADS.items():
                ii, jj = i + di, j + dj
                if ii > n or jj > m:
                    continue
                sa, sb = " ".join(a[i:ii]), " ".join(b[j:jj])
                c = pen + gc_cost(len(sa), len(sb))
                if di and dj and DIGITS.findall(sa) and DIGITS.findall(sa) == DIGITS.findall(sb):
                    c -= 2.0
                if cost[i][j] + c < cost[ii][jj]:
                    cost[ii][jj] = cost[i][j] + c
                    back[ii][jj] = (i, j)
    beads, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj = back[i][j]
        beads.append((a[pi:i], b[pj:j]))
        i, j = pi, pj
    return beads[::-1]


NLLB = "facebook/nllb-200-distilled-600M"
NLLB_LANG = {"pap": "pap_Latn", "en": "eng_Latn", "nl": "nld_Latn"}


class Embedder:
    """Mean-pooled NLLB encoder states on CPU (the GPU is reserved for training)."""

    def __init__(self, threads=4):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(NLLB)
        self.enc = AutoModelForSeq2SeqLM.from_pretrained(NLLB).get_encoder().eval()

    def __call__(self, texts, lang, bs=32):
        out = []
        self.tok.src_lang = NLLB_LANG[lang]
        with self.torch.inference_mode():
            for i in range(0, len(texts), bs):
                b = self.tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=128)
                h = self.enc(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1)
                out.append(self.torch.nn.functional.normalize(v, dim=-1))
        return self.torch.cat(out) if out else self.torch.zeros(0, 1024)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-sim", type=float, default=None, help="default: 99th percentile of shuffled-pair similarity")
    args = ap.parse_args()
    embed = Embedder()
    import fasttext
    lid = fasttext.load_model(str(GLOTLID))

    def langs(texts):
        if not texts:
            return []
        labels, probs = lid.f.multilinePredict(texts, 1, 0.0, "replace")
        return [l[0].replace("__label__", "") for l in labels]

    def share(blocks, want):
        labs = langs(blocks)
        tot = sum(len(b.split()) for b in blocks) or 1
        return sum(len(b.split()) for b, l in zip(blocks, labs) if l == want) / tot

    exact, grams = held_out_keys()
    pages = [json.loads(l) for l in SRC.open(encoding="utf-8")]
    report = {}
    for tl in ("en", "nl"):
        pairs, meta, seen = [], [], set()
        n_twins = n_used = 0
        for pg in pages:
            pb, tb = pg["pap_blocks"], pg.get(f"{tl}_blocks")
            if not tb or not pb:
                continue
            n_twins += 1
            if share(tb, LANG[tl]) < 0.6 or share(pb, "pap_Latn") < 0.5:
                continue
            n_used += 1
            cands = []
            for pa, ta in align(pb, tb):
                if len(pa) != 1 or len(ta) != 1:
                    if pa and ta:
                        cands.append((" ".join(pa), " ".join(ta)))
                    continue
                ps, ts = sentences(pa[0]), sentences(ta[0])
                if len(ps) == 1 and len(ts) == 1:
                    cands.append((pa[0], ta[0]))
                    continue
                for s_p, s_t in align(ps, ts):
                    if s_p and s_t:
                        cands.append((" ".join(s_p), " ".join(s_t)))
            if not cands:
                continue
            labs_p, labs_t = langs([c[0] for c in cands]), langs([c[1] for c in cands])
            for (p, t), lp, lt in zip(cands, labs_p, labs_t):
                wp, wt = len(p.split()), len(t.split())
                if lp != "pap_Latn" or lt != LANG[tl] or p.lower() == t.lower() or "\t" in p + t:
                    continue
                if not (2 <= wp <= 120 and 2 <= wt <= 120) or max(len(p), len(t)) / max(1, min(len(p), len(t))) > 2.2:
                    continue
                if DIGITS.findall(p) != DIGITS.findall(t):
                    continue
                if overlaps_held_out(p, exact, grams) or overlaps_held_out(t, exact, grams):
                    continue
                key = (p.lower(), t.lower())
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((t, p))
                meta.append(pg["pap_url"])
        sims_rand = None
        if pairs:
            ep, et = embed([p for _, p in pairs], "pap"), embed([t for t, _ in pairs], tl)
            sims = (ep * et).sum(-1).tolist()
            perm = list(range(len(pairs)))
            random.Random(0).shuffle(perm)
            sims_rand = sorted((ep * et[perm]).sum(-1).tolist())
            thr = args.min_sim if args.min_sim is not None else sims_rand[int(0.99 * (len(sims_rand) - 1))]
            keep = [i for i, x in enumerate(sims) if x >= thr]
            n_before = len(pairs)
            pairs, meta = [pairs[i] for i in keep], [meta[i] for i in keep]
            print(f"{tl}: similarity threshold {thr:.3f} (shuffled median {sims_rand[len(sims_rand) // 2]:.3f}); "
                  f"kept {len(pairs)} of {n_before}")
        path = OUT / f"gobierno_pap_{tl}.tsv"
        path.write_text("".join(f"{t}\t{p}\n" for t, p in pairs), encoding="utf-8")
        path.with_suffix(".meta.tsv").write_text("".join(u + "\n" for u in meta), encoding="utf-8")
        report[tl] = {"pages_with_twin": n_twins, "pages_really_translated": n_used, "pairs": len(pairs),
                      "pap_words": sum(len(p.split()) for _, p in pairs),
                      "sim_threshold": None if sims_rand is None else round(thr, 3)}
        print(f"{path.relative_to(ROOT)}: {report[tl]}")
    (OUT / "gobierno_align_stats.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
