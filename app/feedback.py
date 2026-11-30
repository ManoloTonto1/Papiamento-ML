"""User feedback store for the demo app: one JSON line per event in data/feedback/feedback.jsonl (git-ignored).

Event fields: timestamp, tab, input, output, models ({"pap2eng", "eng2pap"}), rating ("up" / "down" / "correction"),
correction, note, plus tab-specific extras (e.g. direction).
"""
import csv
import json
import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEEDBACK_PATH = Path(os.environ.get("PAP_FEEDBACK_PATH") or ROOT / "data" / "feedback" / "feedback.jsonl")
COLUMNS = ["timestamp", "tab", "rating", "input", "output", "correction", "note", "direction", "model_pap2eng", "model_eng2pap"]
_lock = threading.Lock()


def log_event(tab, input_text, output_text, rating, models, correction="", note="", **extra):
    event = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tab": tab, "input": input_text, "output": output_text,
             "models": models, "rating": rating, "correction": correction, "note": note, **extra}
    with _lock:
        FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event


def read_events():
    if not FEEDBACK_PATH.exists():
        return []
    with FEEDBACK_PATH.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def flat(e):
    models = e.get("models") or {}
    return {**{c: e.get(c, "") for c in COLUMNS}, "model_pap2eng": models.get("pap2eng", ""), "model_eng2pap": models.get("eng2pap", "")}


def recent_rows(n=50):
    return [[flat(e)[c] for c in COLUMNS] for e in reversed(read_events()[-n:])]


def export_csv(path=None):
    path = Path(path or FEEDBACK_PATH.with_suffix(".csv"))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for e in read_events():
            w.writerow(flat(e))
    return str(path)
