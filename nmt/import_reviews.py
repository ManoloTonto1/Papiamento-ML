"""Read the native-speaker review files in review/ back into the data.

  python nmt/import_reviews.py            # dry run: show what would change
  python nmt/import_reviews.py --apply    # write the changes

What it reads and writes:
  review/18_aruba_test_sentences.tsv -> data/splits/aruba_sent_test.tsv (eng<TAB>pap, no header, keep=y rows only;
                                        eng_fixed or else eng_draft, pap_fixed or else pap). Rewritten each run.
  review/pairs_unsure.tsv            -> data/claude_pairs/batch_*.tsv: pap_fixed replaces the pap column in place
                                        (the first run keeps the original as batch_NN.tsv.bak).
  review/21_rule_pack_sample.tsv     -> data/rulings/arubagov33_review.tsv (rows with a verdict). Rewritten each run.
  review/20_questions.md             -> appended to data/rulings/native_answers.md (answered questions only;
                                        answers already in the file are not appended again).
  translation_feedback.tsv           -> ratings from the local app (serve/): corrections are appended to
                                        data/rulings/native_corrections.tsv (evaluation only, never trained on;
                                        rows already there are skipped); every rating goes to
                                        data/rulings/ui_feedback.tsv (rewritten each run).

The local app (docker compose up) writes all of these to review/answers/: use --review_dir review/answers.

An empty cell or "OK" in a *_fixed column means the draft is right: nothing changes.
"""
import argparse
import datetime as dt
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def is_ok(s):
    return s.strip().lower() in ("", "ok")


def read_tsv(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = lines[0].rstrip("\r").split("\t")
    rows = []
    for n, ln in enumerate(lines[1:], 2):
        if not ln.strip():
            continue
        cells = ln.rstrip("\r").split("\t")
        cells += [""] * (len(header) - len(cells))  # editors drop trailing empty cells
        rows.append((n, {h: c.strip() for h, c in zip(header, cells)}))
    return rows


def clean(s):
    return re.sub(r"\s+", " ", s).strip()


def write(path, text, apply, backup=False):
    if not apply:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup and path.exists() and not path.with_name(path.name + ".bak").exists():  # keep the original
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    path.write_text(text, encoding="utf-8")


def import_18(review, apply, warn):
    src = review / "18_aruba_test_sentences.tsv"
    out = ROOT / "data/splits/aruba_sent_test.tsv"
    if not src.exists():
        return "#18: file missing, skipped"
    kept, dropped, fixed_pap, fixed_eng, open_ = [], 0, 0, 0, 0
    for n, r in read_tsv(src):
        keep = r.get("keep", "").lower()
        if keep in ("y", "yes"):
            eng = r["eng_draft"] if is_ok(r.get("eng_fixed", "")) else r["eng_fixed"]
            pap = r["pap"] if is_ok(r.get("pap_fixed", "")) else r["pap_fixed"]
            fixed_eng += not is_ok(r.get("eng_fixed", ""))
            fixed_pap += not is_ok(r.get("pap_fixed", ""))
            kept.append(f"{clean(eng)}\t{clean(pap)}")
        elif keep in ("n", "no"):
            dropped += 1
        elif keep:
            warn(f"#18 line {n} ({r['id']}): keep={keep!r} is not y/n; skipped")
        else:
            open_ += 1
    if kept:
        old = out.read_text(encoding="utf-8") if out.exists() else None
        new = "\n".join(kept) + "\n"
        if new != old:
            write(out, new, apply)
    return (f"#18: {len(kept)} kept ({fixed_pap} pap fixed, {fixed_eng} eng fixed), {dropped} dropped, "
            f"{open_} not reviewed yet" + (f" -> {out.relative_to(ROOT)}" if kept else ""))


def import_pairs(review, apply, warn):
    src = review / "pairs_unsure.tsv"
    if not src.exists():
        return "pairs: file missing, skipped"
    fixes = {}
    for n, r in read_tsv(src):
        if not is_ok(r.get("pap_fixed", "")):
            fixes[r["id"]] = clean(r["pap_fixed"])
    changed, files = 0, []
    found = set()
    for path in sorted((ROOT / "data/claude_pairs").glob("batch_*.tsv")):
        lines = path.read_text(encoding="utf-8").split("\n")
        header = lines[0].split("\t")
        pi = header.index("pap")
        dirty = False
        for k, ln in enumerate(lines[1:], 1):
            cells = ln.split("\t")
            if cells and cells[0] in fixes:
                found.add(cells[0])
                if cells[pi] != fixes[cells[0]]:
                    print(f"  {cells[0]}: {cells[pi]!r} -> {fixes[cells[0]]!r}")
                    cells[pi] = fixes[cells[0]]
                    lines[k] = "\t".join(cells)
                    changed += 1
                    dirty = True
        if dirty:
            files.append(path.name)
            write(path, "\n".join(lines), apply, backup=True)
    for i in sorted(set(fixes) - found):
        warn(f"pairs: id {i} not found in any batch file")
    return f"pairs: {changed} pap fixes" + (f" in {', '.join(files)}" if files else "")


def import_21(review, apply, warn):
    src = review / "21_rule_pack_sample.tsv"
    out = ROOT / "data/rulings/arubagov33_review.tsv"
    if not src.exists():
        return "#21: file missing, skipped"
    counts, rows = {}, []
    today = dt.date.today().isoformat()
    for n, r in read_tsv(src):
        v = r.get("verdict", "").strip().lower()
        if not v and not r.get("correction"):
            continue
        if v not in ("ok", "wrong", "unsure"):
            warn(f"#21 line {n} ({r['id']}): verdict {v!r} is not OK/wrong/unsure; kept as given")
        counts[v or "(none)"] = counts.get(v or "(none)", 0) + 1
        rows.append("\t".join(clean(x) for x in (r["id"], r["kind"], v, r.get("correction", ""), r.get("notes", ""),
                                                  today, r["content"])))
    if rows:
        header = "id\tkind\tverdict\tcorrection\tnotes\tdate\tcontent"
        write(out, header + "\n" + "\n".join(rows) + "\n", apply)
    summary = ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"
    return f"#21: {len(rows)} verdicts ({summary})" + (f" -> {out.relative_to(ROOT)}" if rows else "")


def import_20(review, apply, warn):
    src = review / "20_questions.md"
    out = ROOT / "data/rulings/native_answers.md"
    if not src.exists():
        return "#20: file missing, skipped"
    text = src.read_text(encoding="utf-8")
    blocks = re.split(r"^### ", text, flags=re.M)[1:]
    answered = []
    for b in blocks:
        qid, _, body = b.partition("\n")
        m = re.search(r"\*\*Answer:\*\*(.*)", body, flags=re.S)
        if not m:
            warn(f"#20 {qid.strip()}: no **Answer:** line found")
            continue
        question = clean(body[: m.start()])
        ans = re.split(r"^(?:---|#{1,3} )", m.group(1), flags=re.M)[0].strip()
        if ans:
            answered.append((qid.strip(), question, ans))
    existing = out.read_text(encoding="utf-8") if out.exists() else ""
    new = [(q, qu, a) for q, qu, a in answered if f"> {qu}\n\n{a}\n" not in existing]
    if new:
        parts = [f"\n## From review/20_questions.md ({dt.date.today().isoformat()})\n"]
        for q, qu, a in new:
            parts.append(f"### {q}\n\n> {qu}\n\n{a}\n")
        head = "" if existing else "# Native-speaker answers\n\nAnswers to data/claude_pairs/QUESTIONS.md (issue #20).\n"
        write(out, existing + head + "\n".join(parts), apply)
    return (f"#20: {len(answered)} answered, {len(new)} new" + (f" -> {out.relative_to(ROOT)}" if new else ""))


def import_feedback(review, apply, warn):
    src = review / "translation_feedback.tsv"
    if not src.exists():
        return "feedback: none yet"
    rows = [r for _, r in read_tsv(src)]
    good = sum(r.get("rating") == "good" for r in rows)
    corr = ROOT / "data/rulings/native_corrections.tsv"
    header = "eng\tmodel_output\tcorrect_pap\tdate\tmodel\tsource\tissues"
    existing = corr.read_text(encoding="utf-8") if corr.exists() else header + "\n"
    seen = {tuple(ln.split("\t")[:3]) for ln in existing.splitlines()[1:]}
    new = []
    for r in rows:
        if r.get("rating") != "bad" or is_ok(r.get("correction", "")):
            continue
        key = (clean(r["input"]), clean(r["model_output"]), clean(r["correction"]))
        if key in seen:
            continue
        seen.add(key)
        issues = ("pap->eng direction (correct is the English). " if r["direction"] == "pap->eng" else "") + r.get("note", "")
        new.append("\t".join((*key, r["created"], r.get("model", ""), "local app (native speaker)", clean(issues))))
    if new:
        write(corr, existing.rstrip("\n") + "\n" + "\n".join(new) + "\n", apply)
    write(ROOT / "data/rulings/ui_feedback.tsv", src.read_text(encoding="utf-8"), apply)
    return (f"feedback: {len(rows)} ratings ({good} good, {len(rows) - good} bad), {len(new)} new corrections"
            + (f" -> {corr.relative_to(ROOT)}" if new else ""))


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write the changes (default: dry run)")
    ap.add_argument("--review_dir", help="folder with the filled-in review files (default: <root>/review)")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="repository root to write into (for testing on a copy)")
    args = ap.parse_args()
    ROOT = Path(args.root).resolve()
    review = Path(args.review_dir) if args.review_dir else ROOT / "review"
    warnings = []
    summary = [f(review, args.apply, warnings.append) for f in (import_18, import_pairs, import_21, import_20, import_feedback)]
    print("\n".join(summary))
    for w in warnings:
        print("WARN", w, file=sys.stderr)
    print("applied" if args.apply else "dry run: nothing written (use --apply)")


if __name__ == "__main__":
    main()
