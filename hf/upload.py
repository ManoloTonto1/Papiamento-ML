"""Upload a release target to the Hugging Face Hub. Dry run by default; uploads only allow-listed files.

Usage:
  python hf/upload.py --target dataset --repo-id grapeseed-tech/papiamento-aruba-pairs              # dry run
  python hf/upload.py --target dataset --repo-id grapeseed-tech/papiamento-aruba-pairs --no-dry-run  # real upload

Safety rules:
- Each target lists exactly which local files go to which repo path (ALLOW). Nothing else can be uploaded:
  no folders, no globs, and no path that resolves outside the repository.
- DENY patterns (news-site scrape, OCR archives, gobierno, mined/QED corpora, training mixes...) are refused even if
  someone adds them to ALLOW by mistake.
- Targets with a "blocked" status refuse a real upload. Resolve the blocker (see hf/LICENSES.md), then change
  the status to "ready" in this file.
- New repos are created private. Make them public on the Hub after a final check, or pass --public.
- Authentication: run `huggingface-cli login` yourself, or set HF_TOKEN. This script never logs in.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # overridable with --root (the checkout that holds checkpoints/)

MODEL_FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]

TARGETS = {
    "translator-en2pap": {
        "repo_type": "model",
        "status": "ready",  # web-crawl overlap accepted by the owner on 2026-11-30 (hf/LICENSES.md)
        "files": {"README.md": "hf/translator-en2pap/README.md",
                  **{f: f"checkpoints/round3_en2pap/checkpoint-4961/{f}" for f in MODEL_FILES}},
    },
    "translator-pap2en": {
        "repo_type": "model",
        "status": "ready",  # web-crawl overlap accepted by the owner on 2026-11-30 (hf/LICENSES.md)
        "files": {"README.md": "hf/translator-pap2en/README.md",
                  **{f: f"checkpoints/round3_pap2en/final/{f}" for f in MODEL_FILES}},
    },
    "topic-classifier": {
        "repo_type": "model",
        "status": "ready",  # weights only; the news text is never released (release policy, hf/LICENSES.md)
        "files": {"README.md": "hf/topic-classifier/README.md",
                  **{f: f"checkpoints/mvp_topic/{f}" for f in
                     ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]}},
    },
    "topic-sib200": {
        "repo_type": "model",
        "status": "ready",  # SIB-200 (CC-BY-SA-4.0) + glot500-base (Apache-2.0); released as CC-BY-SA-4.0
        "files": {"README.md": "hf/topic-sib200/README.md",
                  **{f: f"checkpoints/sib200_glot500-base/{f}" for f in
                     ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]}},
    },
    "dataset": {
        "repo_type": "dataset",
        "status": "ready",  # Claude-written pairs (unreviewed, flagged in the card) + ARUBAGOV33-derived tables; no own pairs
        "files": {
            "README.md": "hf/dataset/README.md",
            "data/everyday_sentences_train.tsv": "hf/dataset/data/everyday_sentences_train.tsv",
            "data/everyday_sentences_validation.tsv": "hf/dataset/data/everyday_sentences_validation.tsv",
            "data/everyday_sentences_test.tsv": "hf/dataset/data/everyday_sentences_test.tsv",
            "data/aruba_lexicon.tsv": "hf/dataset/data/aruba_lexicon.tsv",
            "data/calendar_numbers.tsv": "hf/dataset/data/calendar_numbers.tsv",
            "data/calnum_check.tsv": "hf/dataset/data/calnum_check.tsv",
            "native_rulings.tsv": "hf/dataset/data/native_rulings.tsv",
        },
    },
    "dataset-recipe": {
        "repo_type": "dataset",
        "status": "ready",  # pointers, scores and labels only; no third-party text (see hf/dataset-recipe/README.md)
        "files": {
            "README.md": "hf/dataset-recipe/README.md",
            "rehydrate.py": "hf/dataset-recipe/rehydrate.py",
            "data/nllb_mined_index.tsv": "hf/dataset-recipe/data/nllb_mined_index.tsv",
            "data/news_urls.tsv": "hf/dataset-recipe/data/news_urls.tsv",
            "data/archive_ids.tsv": "hf/dataset-recipe/data/archive_ids.tsv",
            "data/gov_url_pairs.tsv": "hf/dataset-recipe/data/gov_url_pairs.tsv",
        },
    },
}

# Never uploadable, whatever ALLOW says. Matched against the repo-relative local path, case-insensitively.
DENY = re.compile(
    r"legacy/|own_pairs|legacy/data\.txt|legacy/test\.txt|data\.txt|test\.txt|\.pkl$|\.h5$|news_24ora|24ora|topic_data|archive_aruba|archive_more|aruba_sent_candidates|search_index|"
    r"gobierno|/opus/|qed|stage1|stage2|stage3|round2[^b/]|round2\.tsv|round2b\.tsv|processed/round2/|"
    r"flores|sib200_pap|dictionaries|batch1|sample\.txt|papiamento_dictionar|vocabulario|"
    r"\.env|token|secret|training_args\.bin|optimizer\.pt",
    re.IGNORECASE,
)
# The model folders legitimately contain "tokenizer" files; allow exactly those names past the "token" rule.
TOKENIZER_OK = {"tokenizer.json", "tokenizer_config.json"}


def check(target):
    """Return the list of (local Path, repo path) to upload, or exit with every reason it is refused."""
    errors, plan = [], []
    for repo_path, rel in target["files"].items():
        local = (ROOT / rel).resolve()
        rel_norm = local.relative_to(ROOT).as_posix() if local.is_relative_to(ROOT) else None
        if rel_norm is None:
            errors.append(f"outside the repository: {rel}")
            continue
        deny_hit = DENY.search(rel_norm)
        if deny_hit and not (deny_hit.group(0).lower() == "token" and local.name in TOKENIZER_OK):
            errors.append(f"denied by pattern {deny_hit.group(0)!r}: {rel_norm}")
        if not local.is_file():
            errors.append(f"missing file: {rel_norm}")
            continue
        plan.append((local, repo_path))
    if errors:
        sys.exit("REFUSED:\n  " + "\n  ".join(errors))
    return plan


def sha256(path, limit=50 * 2**20):
    if path.stat().st_size > limit:
        return "(large, not hashed)"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, choices=sorted(TARGETS))
    ap.add_argument("--repo-id", required=True, help="e.g. your-user/papiamento-aruba-pairs")
    ap.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=True,
                    help="default: on. Pass --no-dry-run to actually upload.")
    ap.add_argument("--public", action="store_true", help="create the repo public (default: private)")
    ap.add_argument("--root", help="repository checkout that holds checkpoints/ and hf/ (default: this script's repo)")
    args = ap.parse_args()
    global ROOT
    if args.root:
        ROOT = Path(args.root).resolve()

    target = TARGETS[args.target]
    plan = check(target)
    total = sum(p.stat().st_size for p, _ in plan)
    print(f"target: {args.target} -> {target['repo_type']} repo {args.repo_id} "
          f"({'public' if args.public else 'private'}); status: {target['status']}")
    for local, repo_path in plan:
        print(f"  {repo_path:28s} <- {local.relative_to(ROOT)}  {local.stat().st_size/2**20:9.2f} MB  {sha256(local)}")
    print(f"  total {total/2**30:.2f} GB in {len(plan)} files")

    if args.dry_run:
        print("DRY RUN: nothing uploaded. Re-run with --no-dry-run to upload.")
        return
    if not target["status"].startswith("ready"):
        sys.exit(f"REFUSED: target is {target['status']}")

    from huggingface_hub import HfApi  # imported only for a real upload

    api = HfApi()
    api.create_repo(args.repo_id, repo_type=target["repo_type"], private=not args.public, exist_ok=True)
    for local, repo_path in plan:
        print(f"uploading {repo_path} ...", flush=True)
        api.upload_file(path_or_fileobj=str(local), path_in_repo=repo_path, repo_id=args.repo_id,
                        repo_type=target["repo_type"], commit_message=f"Add {repo_path}")
    print("done")


if __name__ == "__main__":
    main()
