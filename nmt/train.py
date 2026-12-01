"""Fine-tune NLLB-200 on eng<->pap pairs, both directions in one model.

Each eng<TAB>pap row becomes two examples (pap->eng and eng->pap). Sized for an 8 GB GPU:
bf16 autocast, Adafactor, gradient checkpointing.

Usage:
  python nmt/train.py --train data/processed/stage1.tsv --dev data/splits/dev.tsv --out checkpoints/stage1 --epochs 1
  python nmt/train.py --model checkpoints/stage1 --train data/processed/stage2.tsv --out checkpoints/stage2 --epochs 4 --lr 5e-5
"""
import argparse
import csv
import random

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from transformers.models.m2m_100.modeling_m2m_100 import shift_tokens_right

LANG = {"eng": "eng_Latn", "pap": "pap_Latn"}


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, path, tok, max_len, eng2pap_only=()):
        """Each row (eng, pap[, source]) gives both directions, except rows whose third column is in
        eng2pap_only (e.g. back-translated pairs, whose English is synthetic): those give eng->pap only."""
        with open(path, encoding="utf-8") as f:
            rows = [r for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 2]
        self.items = [(e, p, d) for e, p, *rest in rows
                      for d in (("eng2pap",) if rest and rest[0] in eng2pap_only else ("pap2eng", "eng2pap"))]
        random.Random(0).shuffle(self.items)
        self.tok, self.max_len = tok, max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        eng, pap, direction = self.items[i]
        src, tgt, sl, tl = (pap, eng, "pap", "eng") if direction == "pap2eng" else (eng, pap, "eng", "pap")
        self.tok.src_lang, self.tok.tgt_lang = LANG[sl], LANG[tl]
        return self.tok(src, text_target=tgt, max_length=self.max_len, truncation=True)


def _ce_sum(h, y, w):
    return F.cross_entropy((h @ w.T).float(), y, reduction="sum")


class ChunkedLossTrainer(Seq2SeqTrainer):
    """Token-level CE without ever materialising [batch, len, 256k] logits.

    The stock path builds full-vocab logits for every position (padding included) and Accelerate then
    upcasts them to fp32: several GB on an 8 GB GPU, which on WSL either spills into shared memory or
    crashes (dxg make_resident ENOMEM). Here the projection runs only on real target tokens, in chunks
    that are recomputed in backward, so only the decoder hidden states are kept. Returns the mean loss
    per micro-batch; the Trainer divides by gradient_accumulation_steps (model_accepts_loss_kwargs=False)."""

    chunk = 1024

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        m = self.accelerator.unwrap_model(model)
        labels = inputs.pop("labels")
        dec_in = shift_tokens_right(labels, m.config.pad_token_id, m.config.decoder_start_token_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = m.model(**inputs, decoder_input_ids=dec_in).last_hidden_state
            mask = labels != -100
            h, y = hidden[mask], labels[mask]
            w = m.lm_head.weight
            total = sum(
                checkpoint(_ce_sum, h[i : i + self.chunk], y[i : i + self.chunk], w, use_reentrant=False)
                for i in range(0, len(y), self.chunk)
            )
        loss = total / len(y)
        return (loss, {"loss": loss}) if return_outputs else loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    p.add_argument("--train", required=True)
    p.add_argument("--dev", default="data/splits/dev.tsv")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--eval_steps", type=int, default=2000)
    p.add_argument("--max_steps", type=int, default=-1, help="stop after N optimizer steps (throughput tests)")
    p.add_argument("--eng2pap_only", default="", help="comma-separated source tags (3rd column) used for eng->pap only")
    p.add_argument("--resume", default=None, help="resume from a checkpoint-N folder of the same run (same data and settings)")
    p.add_argument("--freeze_embed", action="store_true", help="freeze the 256k-token shared embedding/lm_head to save ~2 GB VRAM")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    if args.freeze_embed:
        model.get_input_embeddings().weight.requires_grad_(False)  # tied to lm_head and decoder embed
    train_ds = PairDataset(args.train, tok, args.max_len, tuple(filter(None, args.eng2pap_only.split(","))))
    dev_ds = PairDataset(args.dev, tok, args.max_len)
    print(f"train examples: {len(train_ds)}  dev examples: {len(dev_ds)}")

    targs = Seq2SeqTrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="inverse_sqrt",
        warmup_steps=500,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        gradient_accumulation_steps=args.accum,
        optim="adafactor",
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=True,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=100,
        dataloader_num_workers=4,
        report_to="none",
        prediction_loss_only=True,
    )
    trainer = ChunkedLossTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tok),
        processing_class=tok,
    )
    # M2M100.forward takes **kwargs, so the Trainer assumes the model normalises its loss by
    # num_items_in_batch and skips dividing by gradient_accumulation_steps. It doesn't (plain mean CE),
    # so loss and gradients came out accum-times too large. Make the Trainer do the division.
    trainer.model_accepts_loss_kwargs = False
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(args.out + "/final")
    tok.save_pretrained(args.out + "/final")


if __name__ == "__main__":
    main()
