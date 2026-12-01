"""Native-speaker review and translation feedback, stored in MongoDB.

The review files in review/ (mounted read-only at /review) are loaded into Mongo on start-up. Answers given in the UI
are saved in Mongo and, after every save, written back out to /review-out (= review/answers/ on the host) in the
same formats, so the existing importer reads them unchanged:

  python nmt/import_reviews.py --review_dir review/answers            # dry run
  python nmt/import_reviews.py --review_dir review/answers --apply

Translation feedback (thumbs up/down, corrections) goes to review/answers/translation_feedback.tsv too.
"""
import datetime as dt
import os
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from pymongo import ASCENDING, MongoClient

REVIEW_IN = Path(os.environ.get("REVIEW_DIR", "/review"))
REVIEW_OUT = Path(os.environ.get("REVIEW_OUT", "/review-out"))
db = MongoClient(os.environ.get("MONGO_URL", "mongodb://localhost:27017"))[os.environ.get("MONGO_DB", "papiamento")]
router = APIRouter(prefix="/api")

# Each review set: source file, the columns shown (read-only) and the columns the reviewer fills in.
# prefill: editable column -> source column it starts as (left empty on export when unchanged, which means "OK").
SETS = {
    "20": {"file": "20_questions.md", "title": "Questions about words and grammar", "minutes": "20 min for the top 15",
           "show": ["section", "body"], "edit": ["answer", "explanation"], "prefill": {}, "required": None},
    "21": {"file": "21_rule_pack_sample.tsv", "title": "Official word list check", "minutes": "45 min",
           "show": ["kind", "content"], "edit": ["verdict", "correction", "notes"], "prefill": {},
           "choices": {"verdict": ["ok", "wrong", "unsure"]}, "required": "verdict"},
    "pairs": {"file": "pairs_unsure.tsv", "title": "Unsure translations", "minutes": "1–1.5 h",
              "show": ["eng", "pap_draft", "why_unsure"], "edit": ["pap_fixed", "notes"],
              "prefill": {"pap_fixed": "pap_draft"}, "required": None},
    "18": {"file": "18_aruba_test_sentences.tsv", "title": "Aruban test sentences", "minutes": "2–3 h",
           "show": ["pap", "pap_spelling_flag", "eng_draft"], "edit": ["pap_fixed", "eng_fixed", "keep", "notes"],
           "prefill": {"pap_fixed": "pap", "eng_fixed": "eng_draft"}, "choices": {"keep": ["y", "n"]},
           "required": "keep"},
}
LABELS = {"pap": "Papiamento", "eng": "English", "eng_draft": "English draft (model)", "pap_draft": "Papiamento draft",
          "pap_spelling_flag": "Spelling flags", "why_unsure": "Why unsure", "pap_fixed": "Papiamento (fix if wrong)",
          "eng_fixed": "English (fix if wrong)", "keep": "Keep in test set?", "verdict": "Verdict",
          "correction": "Correction", "notes": "Notes", "answer": "Answer", "kind": "Kind", "content": "Entry",
          "section": "Section", "body": "Question",
          "explanation": "Explanation (optional): why, when it changes, examples. Read by the model that writes training data"}


def now():
    return dt.datetime.now(dt.timezone.utc)


def clean(s):
    return re.sub(r"\s+", " ", s or "").strip()


# ------------------------------------------------------------------ loading
def read_tsv(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = lines[0].split("\t")
    rows = []
    for ln in lines[1:]:
        if ln.strip():
            cells = ln.split("\t") + [""] * len(header)
            rows.append({h: c.strip() for h, c in zip(header, cells)})
    return header, rows


def read_questions(path):
    """20_questions.md -> header text and one row per '### Qn' block (section, qid, body, answer)."""
    text = path.read_text(encoding="utf-8")
    first = re.search(r"^## ", text, flags=re.M)
    head = text[: first.start()] if first else ""
    rows, section = [], ""
    for part in re.split(r"^(?=## |### )", text[len(head):], flags=re.M):
        if part.startswith("## "):
            section = part[3:].split("\n", 1)[0].strip()
            continue
        if not part.startswith("### "):
            continue
        qid, _, body = part[4:].partition("\n")
        q, _, ans = body.partition("**Answer:**")
        ans = re.split(r"^(?:---|#{1,3} )", ans, flags=re.M)[0]  # same rule as nmt/import_reviews.py
        ans, _, expl = ans.partition("**Explanation:**")
        rows.append({"id": qid.strip(), "section": section, "body": q.strip(), "answer": ans.strip(),
                     "explanation": expl.strip()})
    return head, rows


def seed():
    """Upsert every review item. Source columns are refreshed; answers already given in the UI are never touched.
    Answers typed into the files before (if any) are taken over the first time an item is seen."""
    loaded = {}
    for key, s in SETS.items():
        path = REVIEW_IN / s["file"]
        if not path.exists():
            continue
        header, rows = read_questions(path) if key == "20" else read_tsv(path)
        db.meta.update_one({"_id": key}, {"$set": {"header": header}}, upsert=True)
        for order, r in enumerate(rows):
            given = {c: r.get(c, "") for c in s["edit"] if r.get(c, "")}
            db.items.update_one(
                {"_id": f"{key}:{r['id']}"},
                {"$set": {"set": key, "order": order, "rid": r["id"], "src": {c: r.get(c, "") for c in header if c not in s["edit"]}
                          if key != "20" else {"section": r["section"], "body": r["body"]}},
                 "$setOnInsert": {"answer": given, "done": bool(given.get(s["required"])) if s["required"] else bool(given),
                                  "updated": None}},
                upsert=True)
        loaded[key] = len(rows)
    db.items.create_index([("set", ASCENDING), ("order", ASCENDING)])
    return loaded


# ------------------------------------------------------------------ export
def _owner():
    st = REVIEW_IN.stat() if REVIEW_IN.exists() else None
    return (st.st_uid, st.st_gid) if st else None


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    owner = _owner()
    if owner:  # files on the host belong to the user, not root
        for p in (path.parent, path):
            try:
                os.chown(p, *owner)
            except OSError:
                pass


def export():
    written = []
    for key, s in SETS.items():
        meta = db.meta.find_one({"_id": key})
        if not meta:
            continue
        items = list(db.items.find({"set": key}).sort("order", ASCENDING))
        if key == "20":
            out, section = [meta["header"].rstrip() + "\n"], None
            for it in items:
                if it["src"]["section"] != section:
                    section = it["src"]["section"]
                    out.append(f"\n## {section}\n")
                expl = (it["answer"].get("explanation") or "").strip()
                out.append(f"\n### {it['rid']}\n\n{it['src']['body']}\n\n**Answer:** {clean(it['answer'].get('answer', ''))}\n\n"
                           + (f"**Explanation:** {expl}\n\n" if expl else ""))
            text = "".join(out)
        else:
            header = meta["header"]
            lines = ["\t".join(header)]
            for it in items:
                row = dict(it["src"])
                for c in s["edit"]:
                    v = clean(it["answer"].get(c, ""))
                    if c in s["prefill"] and v == clean(row.get(s["prefill"][c], "")):
                        v = ""  # unchanged draft = OK
                    row[c] = v
                lines.append("\t".join(clean(row.get(h, "")) for h in header))
            text = "\n".join(lines) + "\n"
        _write(REVIEW_OUT / s["file"], text)
        written.append(s["file"])
    fb = list(db.feedback.find().sort("created", ASCENDING))
    if fb:
        cols = ["created", "direction", "input", "model_output", "rating", "correction", "note", "model"]
        lines = ["\t".join(cols)]
        for f in fb:
            f = {**f, "created": f["created"].date().isoformat()}
            lines.append("\t".join(clean(str(f.get(c, "") or "")) for c in cols))
        _write(REVIEW_OUT / "translation_feedback.tsv", "\n".join(lines) + "\n")
        written.append("translation_feedback.tsv")
    return written


# ------------------------------------------------------------------ API
@router.get("/review/sets")
def sets():
    out = []
    for key, s in SETS.items():
        total = db.items.count_documents({"set": key})
        if total:
            out.append({"key": key, "title": s["title"], "minutes": s["minutes"], "total": total,
                        "done": db.items.count_documents({"set": key, "done": True})})
    return out


@router.get("/review/{key}")
def items(key: str):
    s = SETS.get(key) or _404()
    rows = list(db.items.find({"set": key}, {"set": 0}).sort("order", ASCENDING))
    for r in rows:
        r["id"] = r.pop("_id")
        if r.get("updated"):
            r["updated"] = r["updated"].isoformat()
    return {"key": key, "title": s["title"], "show": s["show"], "edit": s["edit"], "prefill": s["prefill"],
            "choices": s.get("choices", {}), "required": s["required"], "labels": LABELS, "items": rows}


class Answer(BaseModel):
    answer: dict[str, str]


@router.put("/review/{key}/{rid}")
def save(key: str, rid: str, body: Answer):
    s = SETS.get(key) or _404()
    ans = {c: (body.answer.get(c) or "").strip() for c in s["edit"]}
    for c, opts in s.get("choices", {}).items():
        if ans[c] and ans[c].lower() not in opts:
            raise HTTPException(400, f"{c} must be one of {opts}")
        ans[c] = ans[c].lower()
    if s["required"] and not ans[s["required"]]:
        raise HTTPException(400, f"{LABELS[s['required']]} is required")
    r = db.items.update_one({"_id": f"{key}:{rid}"}, {"$set": {"answer": ans, "done": True, "updated": now()}})
    if not r.matched_count:
        _404()
    export()
    return {"ok": True}


class Feedback(BaseModel):
    direction: str
    input: str
    model_output: str
    rating: str  # good | bad
    correction: str = ""
    note: str = ""
    model: str = ""


@router.post("/feedback")
def feedback(f: Feedback):
    if f.rating not in ("good", "bad") or f.direction not in ("eng->pap", "pap->eng"):
        raise HTTPException(400, "rating must be good/bad, direction eng->pap or pap->eng")
    db.feedback.insert_one({**f.model_dump(), "created": now()})
    export()
    return {"ok": True, "total": db.feedback.count_documents({})}


@router.get("/feedback")
def feedback_list(limit: int = 50):
    rows = list(db.feedback.find({}, {"_id": 0}).sort("created", -1).limit(limit))
    for r in rows:
        r["created"] = r["created"].isoformat()
    return {"total": db.feedback.count_documents({}), "items": rows}


@router.post("/review/export")
def export_now():
    return {"written": export(), "to": "review/answers/"}


def _404():
    raise HTTPException(404, "not found")
