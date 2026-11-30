"""Papiamento sentiment (MVP): translate pap->eng with the NLLB translator, then classify the English with an
off-the-shelf sentiment model (positive / neutral / negative). No Papiamento sentiment training data exists yet.

Usage:
    python nmt/sentiment.py "Mi ta hopi contento cu e servicio."
    python nmt/sentiment.py --eval data/splits/sentiment_smoke.tsv     # smoke test, not a benchmark

The smoke file is a TSV with a header row: label<TAB>text.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import PapiamentoToolkit  # noqa: E402

_kit = None


def sentiment(text, toolkit=None):
    """Return {"label", "scores", "english"} for a Papiamento text. Builds a shared toolkit on first call."""
    global _kit
    if toolkit is None:
        _kit = _kit or PapiamentoToolkit()
        toolkit = _kit
    return toolkit.sentiment(text, lang="pap")


def evaluate(path, toolkit):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    confusion, correct = Counter(), 0
    for r in rows:
        res = toolkit.sentiment(r["text"])
        ok = res["label"] == r["label"]
        correct += ok
        confusion[(r["label"], res["label"])] += 1
        print(f"{'OK ' if ok else 'XX '} gold={r['label']:<8} pred={res['label']:<8} {r['text']}\n      -> {res['english']}")
    labels = ["positive", "neutral", "negative"]
    print(f"\nSmoke test (hand-made, n={len(rows)}; not a benchmark): accuracy {correct / len(rows):.1%}")
    print("gold \\ pred  " + "  ".join(f"{l:>8}" for l in labels))
    for g in labels:
        print(f"{g:<12} " + "  ".join(f"{confusion[(g, p)]:>8}" for p in labels))
    return correct / len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text", nargs="?", help="Papiamento text to classify")
    p.add_argument("--eval", help="TSV (label<TAB>text) to score")
    p.add_argument("--translator", help="NLLB folder or hub id (default: TRANSLATOR_PATH / mvp_translator / fallback)")
    p.add_argument("--device", help="cuda or cpu (default: GPU if free)")
    args = p.parse_args()
    if not args.text and not args.eval:
        p.error("give a text or --eval FILE")

    kit = PapiamentoToolkit(translator_path=args.translator, device=args.device)
    print(f"# {kit.describe()}", file=sys.stderr)
    if args.eval:
        evaluate(args.eval, kit)
    else:
        res = kit.sentiment(args.text)
        print(f"{res['label']}  {', '.join(f'{k}={v:.2f}' for k, v in res['scores'].items())}\nEnglish: {res['english']}")


if __name__ == "__main__":
    main()
