"""Translate English <-> Papiamento from stdin or a file with any NLLB model (local folder or Hugging Face repo id).

  echo "The meeting is on Monday." | python nmt/translate_cli.py --model checkpoints/round2b/final --src eng --tgt pap --aruban_spelling
  python nmt/translate_cli.py --model grapeseed-tech/nllb-600m-papiamento-aruba-pap2en --src pap --tgt eng -i in.txt -o out.txt

One input line = one output line (empty lines stay empty). Long lines are split into sentences and rejoined.
--aruban_spelling (eng->pap only) runs the output through the Curaçao->Aruban converter in nmt/education.py
(needs the ARUBAGOV33 files in data/raw/arubagov33). --show_raw also prints the unconverted model output (tab-separated).
Run it without input (or with --interactive) to type sentences and get each translation back.
"""
import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import LANG, split_sentences  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local folder or HF repo id")
    ap.add_argument("--src", choices=list(LANG), required=True)
    ap.add_argument("--tgt", choices=list(LANG), required=True)
    ap.add_argument("-i", "--input", help="input file (default: stdin)")
    ap.add_argument("-o", "--output", help="output file (default: stdout)")
    ap.add_argument("--aruban_spelling", action="store_true", help="convert Papiamento output to Aruban spelling")
    ap.add_argument("--show_raw", action="store_true", help="with --aruban_spelling: print converted<TAB>raw")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--interactive", action="store_true",
                    help="type sentences and get translations back (default when stdin is a terminal and no -i)")
    args = ap.parse_args()
    if args.src == args.tgt:
        ap.error("--src and --tgt must differ")
    if args.aruban_spelling and args.tgt != "pap":
        ap.error("--aruban_spelling only applies when --tgt pap")

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, src_lang=LANG[args.src])
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype).to(args.device).eval()
    bos = tok.convert_tokens_to_ids(LANG[args.tgt])
    convert = None
    if args.aruban_spelling:
        from education import SpellingConverter
        convert = SpellingConverter().convert

    def translate(lines):
        sents, owner = [], []  # every sentence, and the line it belongs to
        for n, line in enumerate(lines):
            for s in split_sentences(line):
                sents.append(s)
                owner.append(n)
        out = []
        with torch.inference_mode():
            for i in range(0, len(sents), args.batch):
                batch = tok(sents[i : i + args.batch], return_tensors="pt", padding=True, truncation=True, max_length=256)
                gen = model.generate(**batch.to(args.device), forced_bos_token_id=bos, num_beams=args.beams, max_length=256)
                out += tok.batch_decode(gen, skip_special_tokens=True)
        joined = [[] for _ in lines]
        for n, t in zip(owner, out):
            joined[n].append(t)
        result = []
        for parts in joined:
            raw = " ".join(parts)
            if convert:
                text = convert(raw)["text"]
                result.append(f"{text}\t{raw}" if args.show_raw else text)
            else:
                result.append(raw)
        return result

    if args.interactive or (not args.input and sys.stdin.isatty()):
        try:
            import readline  # noqa: F401  (arrow keys and history in input())
        except ImportError:
            pass
        print(f"{args.src} -> {args.tgt}. Type a sentence and press Enter. Ctrl-D or 'exit' to quit.", file=sys.stderr)
        while True:
            try:
                line = input(f"{args.src}> ")
            except (EOFError, KeyboardInterrupt):
                print(file=sys.stderr)
                break
            if line.strip().lower() in {"exit", "quit", ":q"}:
                break
            if line.strip():
                print(f"{args.tgt}> {translate([line])[0]}", flush=True)
        return

    lines = (open(args.input, encoding="utf-8") if args.input else sys.stdin).read().splitlines()
    result = translate(lines)
    dest = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    dest.write("\n".join(result) + ("\n" if result else ""))


if __name__ == "__main__":
    main()
