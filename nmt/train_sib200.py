"""Standard benchmark: fine-tune an encoder on SIB-200 Papiamento (7 topics) and report test accuracy.

Input: data/splits/sib200_pap_{train,dev,test}.tsv (label<TAB>text; 701/99/204 rows).
This is separate from the 24ora news classifier (different labels); it gives a number comparable with
published SIB-200 results. Output model: checkpoints/sib200_<name> (not used by the app).

Usage: python nmt/train_sib200.py --model FacebookAI/xlm-roberta-base
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                          TrainingArguments)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_classifier import Enc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def read(split):
    with open(ROOT / f"data/splits/sib200_pap_{split}.tsv", encoding="utf-8") as f:
        return [(r[0], r[1]) for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) == 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--freeze_embed", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    data = {s: read(s) for s in ("train", "dev", "test")}
    names = sorted({l for l, _ in data["train"]})
    l2i = {n: i for i, n in enumerate(names)}
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(names), id2label=dict(enumerate(names)), label2id=l2i)
    if args.freeze_embed:
        model.get_input_embeddings().weight.requires_grad_(False)
    ds = {s: Enc([t for _, t in v], [l2i[l] for l, _ in v], tok, 256) for s, v in data.items()}

    def metrics(ev):
        pred = ev.predictions.argmax(-1)
        return {"accuracy": accuracy_score(ev.label_ids, pred), "macro_f1": f1_score(ev.label_ids, pred, average="macro")}

    out = ROOT / "checkpoints" / f"sib200_{args.model.split('/')[-1]}"
    targs = TrainingArguments(
        output_dir=str(out) + "_work", num_train_epochs=args.epochs, learning_rate=args.lr, warmup_steps=0.1,
        weight_decay=0.01, per_device_train_batch_size=args.batch, per_device_eval_batch_size=64,
        bf16=torch.cuda.is_available(), use_cpu=not torch.cuda.is_available(), eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="accuracy",
        logging_steps=20, report_to=[], seed=args.seed)
    trainer = Trainer(model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["dev"],
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    trainer.train()
    res = trainer.predict(ds["test"])
    pred, y = res.predictions.argmax(-1), res.label_ids
    acc, mf1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    print(f"\n=== SIB-200 pap_Latn test ({args.model}, n={len(y)}, {len(names)} labels) ===")
    print(f"accuracy {acc:.3f}   macro-F1 {mf1:.3f}")
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "metrics.json").write_text(json.dumps({"model": args.model, "accuracy": acc, "macro_f1": mf1, "n_test": int(len(y))}, indent=1))


if __name__ == "__main__":
    main()
