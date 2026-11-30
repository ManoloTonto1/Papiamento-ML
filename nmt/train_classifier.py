"""Topic classifier for Papiamento news, trained on 24ora.com categories.

Input:  data/raw/news_24ora/posts.jsonl (title, text, date, category ids) and categories.json (id -> name).
Output: checkpoints/mvp_topic (HF folder with id2label) plus label_mapping.json and metrics.json in it.

Label set:
 - drop catch-all / format categories (Featured, Video, Uncategorized);
 - merge small related ones (Region -> Internacional, Carnaval -> Arte & Entretenimento);
 - keep the --max_labels most frequent remaining labels with at least --min_count posts; drop the rest;
 - a post with several kept labels gets the most specific one (rarest in the corpus); "Local" (the
   general news bucket) only when nothing else applies.
Input text: title + first 400 tokens of the body (nmt/pipeline.py:topic_input, also used at inference).
Split by date: the latest 10 % is the test set, the 5 % before it the dev set, the rest train; exact
duplicate titles are dropped first. "Local" is down-sampled in train only (--cap); dev/test keep the real mix.

Usage:
  python nmt/train_classifier.py                                    # xlm-roberta-base
  python nmt/train_classifier.py --model cis-lmu/glot500-base --freeze_embed
  python nmt/train_classifier.py --sib data/splits/sib200_pap_test.tsv   # also zero-shot SIB-200 on shared labels
"""
import argparse
import csv
import html
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                          TrainingArguments)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import topic_input  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DROP = {"Featured", "Video", "Uncategorized"}
MERGE = {"Region": "Internacional", "Carnaval": "Arte & Entretenimento"}
FALLBACK = "Local"
# SIB-200 labels that have a 24ora counterpart; the others (science/technology, travel, health, geography) do not.
TEMPLATE = {"Obituario", "Loteria"}  # near-template text; also report macro-F1 without them
SIB_MAP = {"politics": "Politica", "sports": "Deporte", "entertainment": "Arte & Entretenimento"}


def load_posts(news_dir):
    cats = {int(k): html.unescape(v["name"]) for k, v in json.loads((news_dir / "categories.json").read_text()).items()}
    posts = [json.loads(l) for l in (news_dir / "posts.jsonl").open(encoding="utf-8")]
    for p in posts:
        names = {MERGE.get(cats.get(c, "?"), cats.get(c, "?")) for c in p["categories"]}
        p["cat_names"] = sorted(names - DROP)
    return posts


def build_labels(posts, max_labels, min_count):
    freq = Counter(n for p in posts for n in p["cat_names"])
    kept = [n for n, c in freq.most_common() if c >= min_count][:max_labels]
    dropped = {n: c for n, c in freq.items() if n not in kept}
    labelled = []
    for p in posts:
        mine = [n for n in p["cat_names"] if n in kept]
        specific = [n for n in mine if n != FALLBACK]
        if specific:
            p["label"] = min(specific, key=lambda n: freq[n])  # rarest = most specific
        elif mine:
            p["label"] = FALLBACK
        else:
            continue
        labelled.append(p)
    return kept, freq, dropped, labelled


def date_split(posts, test_frac, dev_frac):
    seen, uniq = set(), []
    for p in sorted(posts, key=lambda p: p["date"]):
        key = p["title"].strip().lower()
        if key and key not in seen:
            seen.add(key)
            uniq.append(p)
    n = len(uniq)
    t0, d0 = int(n * (1 - test_frac)), int(n * (1 - test_frac - dev_frac))
    return uniq[:d0], uniq[d0:t0], uniq[t0:]


class Enc(Dataset):
    def __init__(self, texts, labels, tok, max_len):
        self.enc = tok(texts, truncation=True, max_length=max_len)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i], "labels": self.labels[i]}


def texts_of(posts, tok):
    return [topic_input(html.unescape(p["title"]), p["text"], tok) for p in posts]


def confusion_summary(y, pred, names, top=8):
    cm = confusion_matrix(y, pred, labels=range(len(names)))
    width = max(len(n) for n in names)
    short = [n[:6] for n in names]
    lines = [" " * (width + 1) + " ".join(f"{s:>6}" for s in short)]
    lines += [f"{names[i]:<{width}} " + " ".join(f"{v:>6}" for v in row) for i, row in enumerate(cm)]
    off = [(cm[i, j], names[i], names[j]) for i in range(len(names)) for j in range(len(names)) if i != j and cm[i, j]]
    lines.append("\nMost frequent confusions (gold -> predicted):")
    lines += [f"  {c:>4}  {g} -> {p}" for c, g, p in sorted(off, reverse=True)[:top]]
    return "\n".join(lines), cm.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--news", default=str(ROOT / "data/raw/news_24ora"))
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--out", default=str(ROOT / "checkpoints/mvp_topic"))
    ap.add_argument("--max_labels", type=int, default=12)
    ap.add_argument("--min_count", type=int, default=150)
    ap.add_argument("--cap", type=int, default=4000, help="max train examples per label (down-samples Local)")
    ap.add_argument("--test_frac", type=float, default=0.10)
    ap.add_argument("--dev_frac", type=float, default=0.05)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--freeze_embed", action="store_true", help="freeze word embeddings (saves memory for Glot500)")
    ap.add_argument("--sib", default=str(ROOT / "data/splits/sib200_pap_test.tsv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    posts = load_posts(Path(args.news))
    kept, freq, dropped, labelled = build_labels(posts, args.max_labels, args.min_count)
    print(f"{len(posts)} posts; {len(labelled)} with a kept label")
    print("Category frequency after dropping", sorted(DROP), "and merging", MERGE)
    for n, c in freq.most_common():
        print(f"  {c:>6}  {n}{'' if n in kept else '   (dropped: rare)'}")
    final = Counter(p["label"] for p in labelled)
    print("Final label counts (one label per post, most specific wins):")
    for n, c in final.most_common():
        print(f"  {c:>6}  {n}")

    names = sorted(kept)
    l2i = {n: i for i, n in enumerate(names)}
    train, dev, test = date_split(labelled, args.test_frac, args.dev_frac)
    print(f"Split by date: train {len(train)} (to {train[-1]['date'][:10]}), dev {len(dev)} "
          f"({dev[0]['date'][:10]}..{dev[-1]['date'][:10]}), test {len(test)} ({test[0]['date'][:10]}..{test[-1]['date'][:10]})")
    by_label = {}
    for p in train:
        by_label.setdefault(p["label"], []).append(p)
    train = [p for ps in by_label.values() for p in random.sample(ps, min(len(ps), args.cap))]
    random.shuffle(train)
    print("Train after cap:", dict(Counter(p["label"] for p in train).most_common()))

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(names), id2label=dict(enumerate(names)), label2id=l2i)
    if args.freeze_embed:
        model.get_input_embeddings().weight.requires_grad_(False)

    ds = {k: Enc(texts_of(v, tok), [l2i[p["label"]] for p in v], tok, args.max_len)
          for k, v in (("train", train), ("dev", dev), ("test", test))}

    def metrics(ev):
        pred = ev.predictions.argmax(-1)
        return {"accuracy": accuracy_score(ev.label_ids, pred), "macro_f1": f1_score(ev.label_ids, pred, average="macro")}

    targs = TrainingArguments(
        output_dir=args.out + "_work", num_train_epochs=args.epochs, learning_rate=args.lr, warmup_steps=0.06,
        weight_decay=0.01, per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch * 2,
        gradient_accumulation_steps=args.accum, bf16=torch.cuda.is_available(), use_cpu=not torch.cuda.is_available(), eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="macro_f1", logging_steps=50,
        report_to=[], seed=args.seed, dataloader_num_workers=2)
    trainer = Trainer(model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["dev"],
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    trainer.train()

    out = trainer.predict(ds["test"])
    y, pred = out.label_ids, out.predictions.argmax(-1)
    acc, mf1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    topical = [i for i, n in enumerate(names) if n not in TEMPLATE]
    mf1_topical = f1_score(y, pred, labels=topical, average="macro", zero_division=0)
    majority = Counter(y.tolist()).most_common(1)[0][1] / len(y)
    report = classification_report(y, pred, labels=range(len(names)), target_names=names, digits=3, zero_division=0)
    cm_text, cm = confusion_summary(y, pred, names)
    print(f"\n=== 24ora test (latest {args.test_frac:.0%} by date, n={len(y)}) ===")
    print(f"accuracy {acc:.3f}   macro-F1 {mf1:.3f}   macro-F1 without {sorted(TEMPLATE)} {mf1_topical:.3f}   "
          f"(majority-class accuracy {majority:.3f}; {len(posts)} posts scraped)")
    print(report)
    print(cm_text)
    results = {"model": args.model, "dev_macro_f1": trainer.state.best_metric, "labels": names, "n_test": int(len(y)), "accuracy": acc, "macro_f1": mf1,
               "macro_f1_without_template": mf1_topical, "n_posts": len(posts),
               "majority_baseline": majority, "report": report, "confusion": cm,
               "split": {"train": len(train), "dev": len(dev), "test": len(test), "test_from": test[0]["date"]}}

    if args.sib and Path(args.sib).exists():
        with open(args.sib, encoding="utf-8") as f:
            sib = [(r[0], r[1]) for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) == 2 and r[0] in SIB_MAP]
        sib_names = [SIB_MAP[g] for g, _ in sib]
        sub = [l2i[n] for n in dict.fromkeys(SIB_MAP.values()) if n in l2i]
        if sib and len(sub) == len(SIB_MAP):
            sds = Enc([t for _, t in sib], [l2i[n] for n in sib_names], tok, args.max_len)
            logits = trainer.predict(sds).predictions
            pred_sub = np.array(sub)[logits[:, sub].argmax(-1)]
            gold = np.array([l2i[n] for n in sib_names])
            sib_acc = float((pred_sub == gold).mean())
            sib_f1 = f1_score(gold, pred_sub, average="macro")
            print(f"\n=== SIB-200 pap test, zero-shot on the {len(SIB_MAP)} shared labels {SIB_MAP} (n={len(sib)}) ===")
            print(f"accuracy {sib_acc:.3f}   macro-F1 {sib_f1:.3f}   (prediction restricted to the shared labels; chance {1/len(sub):.3f})")
            print("Note: SIB-200 Papiamento is FLORES sentences in Curaçao spelling, one sentence each, not news articles.")
            results["sib200_zero_shot"] = {"n": len(sib), "labels": SIB_MAP, "accuracy": sib_acc, "macro_f1": sib_f1}

    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    Path(args.out, "label_mapping.json").write_text(json.dumps(
        {"drop": sorted(DROP), "merge": MERGE, "kept": names, "fallback": FALLBACK,
         "rare_dropped": dropped, "rule": "most specific (rarest) kept label wins; Local only if nothing else"},
        indent=1, ensure_ascii=False))
    Path(args.out, "metrics.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
