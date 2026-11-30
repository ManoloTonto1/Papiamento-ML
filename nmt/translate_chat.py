"""Interactive translator that detects the input language: type English and get Papiamento, type Papiamento and get
English.

  python nmt/translate_chat.py          (or: make translate)

Language ID: GlotLID (cis-lmu/glotlid). Only eng_Latn and pap_Latn are compared, so Spanish- or Dutch-looking input
still goes to whichever of the two is more likely. Start a line with "en:" or "pap:" to force the source language.
Papiamento output goes through the Curaçao->Aruban spelling converter (needs data/raw/arubagov33).
"""
import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import LANG, split_sentences  # noqa: E402

EN2PAP = "grapeseed-tech/nllb-600m-papiamento-aruba-en2pap"
PAP2EN = "grapeseed-tech/nllb-600m-papiamento-aruba-pap2en"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--en2pap", default=EN2PAP, help="local folder or HF repo id")
    ap.add_argument("--pap2en", default=PAP2EN, help="local folder or HF repo id")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--beams", type=int, default=4)
    args = ap.parse_args()

    import fasttext
    from huggingface_hub import hf_hub_download
    from education import SpellingConverter

    print("Loading models ...", file=sys.stderr)
    fasttext.FastText.eprint = lambda *a, **k: None  # silence the load_model warning
    lid = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model.bin"))
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    models = {}
    for src, tgt, path in [("eng", "pap", args.en2pap), ("pap", "eng", args.pap2en)]:
        tok = AutoTokenizer.from_pretrained(path, src_lang=LANG[src])
        model = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=dtype).to(args.device).eval()
        models[src] = (tok, model, tok.convert_tokens_to_ids(LANG[tgt]))
    aruban = SpellingConverter().convert

    def detect(text):
        # low-level call: fasttext's numpy wrapper breaks under NumPy 2
        preds = dict((label, p) for p, label in lid.f.predict(text.replace("\n", " ") + "\n", 50, 0.0, "strict"))
        return "pap" if preds.get("__label__pap_Latn", 0) >= preds.get("__label__eng_Latn", 0) else "eng"

    def translate(text, src):
        tok, model, bos = models[src]
        sents = split_sentences(text) or [text]
        with torch.inference_mode():
            batch = tok(sents, return_tensors="pt", padding=True, truncation=True, max_length=256).to(args.device)
            gen = model.generate(**batch, forced_bos_token_id=bos, num_beams=args.beams, max_length=256)
        out = " ".join(tok.batch_decode(gen, skip_special_tokens=True))
        return aruban(out)["text"] if src == "eng" else out

    try:
        import readline  # noqa: F401  (arrow keys and history in input())
    except ImportError:
        pass
    print("Type English or Papiamento and press Enter. Prefix 'en:' or 'pap:' to force the language. "
          "Ctrl-D or 'exit' to quit.", file=sys.stderr)
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            break
        if line.lower() in {"exit", "quit", ":q"}:
            break
        if not line:
            continue
        head, _, rest = line.partition(":")
        if head.strip().lower() in {"en", "eng", "pap"} and rest.strip():
            src, line = ("eng" if head.strip().lower() != "pap" else "pap"), rest.strip()
        else:
            src = detect(line)
        tgt = "pap" if src == "eng" else "eng"
        print(f"[{src}->{tgt}] {translate(line, src)}", flush=True)


if __name__ == "__main__":
    main()
