"""Local translator server: English <-> Papiamento (Aruba) with automatic language detection.

  docker compose up            API on http://localhost:8000, web app on http://localhost:3000

POST /api/translate {"text": "...", "src": "auto" | "eng" | "pap"}  ->  {"src", "tgt", "translation", "model"}
GET  /health                                                         ->  {"ok": true, "models": "ready" | "loading", ...}
Review and feedback endpoints: see serve/review.py.

Models come from the Hugging Face Hub on first start and are cached in the hf-cache volume.
"""
import asyncio
import os
import sys
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nmt"))
from pipeline import LANG, split_sentences  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review  # noqa: E402

EN2PAP = os.environ.get("EN2PAP", "grapeseed-tech/nllb-600m-papiamento-aruba-en2pap")
PAP2EN = os.environ.get("PAP2EN", "grapeseed-tech/nllb-600m-papiamento-aruba-pap2en")
DEVICE = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
BEAMS = int(os.environ.get("BEAMS", "4"))
MAX_CHARS = int(os.environ.get("MAX_CHARS", "2000"))
state = {}


def load_models():
    import fasttext
    from huggingface_hub import hf_hub_download
    from education import SpellingConverter

    fasttext.FastText.eprint = lambda *a, **k: None
    state["lid"] = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model.bin"))
    dtype = torch.bfloat16 if DEVICE.startswith("cuda") else torch.float32
    if DEVICE == "cpu":
        torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 4)))
    state["models"] = {}
    for src, tgt, path in [("eng", "pap", EN2PAP), ("pap", "eng", PAP2EN)]:
        tok = AutoTokenizer.from_pretrained(path, src_lang=LANG[src])
        model = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=dtype).to(DEVICE).eval()
        state["models"][src] = (tok, model, tok.convert_tokens_to_ids(LANG[tgt]))
    state["aruban"] = SpellingConverter().convert
    state["ready"] = True
    print(f"models ready on {DEVICE}", flush=True)


def load_safely():
    try:
        load_models()
    except Exception as e:  # keep the review UI up even if a model download fails
        state["error"] = repr(e)
        print("model load failed:", e, flush=True)


@asynccontextmanager
async def lifespan(app):
    for attempt in range(30):  # Mongo may still be starting
        try:
            print("review items loaded:", review.seed(), flush=True)
            break
        except Exception as e:
            print("waiting for MongoDB:", e, flush=True)
            time.sleep(2)
    threading.Thread(target=load_safely, daemon=True).start()
    yield


app = FastAPI(title="Papiamento translator", lifespan=lifespan)
app.include_router(review.router)


class Req(BaseModel):
    text: str = Field(min_length=1)
    src: str = "auto"


def detect(text):
    # low-level call: fasttext's numpy wrapper breaks under NumPy 2
    preds = {label: p for p, label in state["lid"].f.predict(text.replace("\n", " ") + "\n", 50, 0.0, "strict")}
    return "pap" if preds.get("__label__pap_Latn", 0) >= preds.get("__label__eng_Latn", 0) else "eng"


GPU_LOCK = asyncio.Lock()  # one generation at a time; requests waiting here are dropped once their client leaves
CACHE: OrderedDict = OrderedDict()
CACHE_SIZE = 500


def run_translation(text, src):
    tok, model, bos = state["models"][src]
    out = []
    for para in text.split("\n"):
        sents = split_sentences(para)
        if not sents:
            out.append("")
            continue
        with torch.inference_mode():
            batch = tok(sents, return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
            gen = model.generate(**batch, forced_bos_token_id=bos, num_beams=BEAMS, max_length=256)
        para_out = " ".join(tok.batch_decode(gen, skip_special_tokens=True))
        out.append(state["aruban"](para_out)["text"] if src == "eng" else para_out)
    return "\n".join(out)


@app.post("/api/translate")
async def translate(req: Req, request: Request):
    if not state.get("ready"):
        raise HTTPException(503, state.get("error") or "models are still loading (first start downloads ~5 GB)")
    text = req.text.strip()
    if len(text) > MAX_CHARS:
        raise HTTPException(413, f"text longer than {MAX_CHARS} characters")
    src = detect(text) if req.src == "auto" else req.src
    if src not in state["models"]:
        raise HTTPException(400, "src must be auto, eng or pap")
    key = (src, text)
    if key in CACHE:
        CACHE.move_to_end(key)
        translation = CACHE[key]
    else:
        async with GPU_LOCK:
            if await request.is_disconnected():  # superseded by a newer request while queued
                raise HTTPException(499, "client went away")
            translation = await run_in_threadpool(run_translation, text, src)
        CACHE[key] = translation
        if len(CACHE) > CACHE_SIZE:
            CACHE.popitem(last=False)
    return {"src": src, "tgt": "pap" if src == "eng" else "eng", "translation": translation,
            "model": EN2PAP if src == "eng" else PAP2EN}


@app.get("/health")
def health():
    return {"ok": True, "models": "ready" if state.get("ready") else ("error" if "error" in state else "loading"),
            "device": DEVICE}
