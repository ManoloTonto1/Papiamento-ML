"""Hybrid (BM25 + dense) search index over Papiamento documents: government, culture and news.

Input:  data/mono/docs_{aw,cw,mixed}.jsonl from nmt/clean_mono.py, one document per line with
        source, domain (government / culture / news), url, title, date, categories, orthography, text.
Output: data/index/passages.jsonl (one passage per line, with its document metadata),
        data/index/emb.npy (float16, L2-normalised dense embeddings, same order), data/index/meta.json.

Chunking: paragraphs are packed into passages of ~CHUNK_WORDS words (an over-long paragraph is cut into
windows); each passage is embedded as "<title>\\n<passage>".
Rebuild-friendly: re-running reuses the embedding of every passage whose text is unchanged (keyed by a hash),
so only new or changed passages are embedded as the scrapes grow.

Ranking: BM25 (rank_bm25, accent- and case-folded tokens) and dense cosine similarity each rank the passages
that pass the filters; the two rankings are fused with reciprocal rank fusion (RRF, k=60).
After fusion each passage's score is multiplied by a prior (SOURCE_PRIOR, ARCHIVE_PRIOR, RECENCY_BOOST below).
Filters: archive (True / False: only or no archive.org scans), domain (government / culture / education / news / religion / other), source (gobierno_aw, news_24ora,
archive_aruba, archive_more), orthography (aw / cw / mixed), date range (ISO dates; undated
documents, such as most government pages, always pass a date filter).

Usage:
  python nmt/search_index.py build [--model intfloat/multilingual-e5-base] [--device cuda]
  python nmt/search_index.py query "aplica pa beca di estudio" [--k 5] [--domain government]
"""
import argparse
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "data" / "index"
DOCS = [ROOT / "data" / "mono" / f"docs_{o}.jsonl" for o in ("aw", "cw", "mixed")]
DEFAULT_EMBEDDER = "intfloat/multilingual-e5-base"  # best on FLORES pap<->eng retrieval (nmt/embed_benchmark.py)
CHUNK_WORDS, MAX_WORDS, MIN_WORDS = 250, 300, 12
RRF_K, CANDIDATES = 60, 200
# Source priors applied after RRF fusion (multiplicative; tune here). Most questions are about current services, so
# official gobierno.aw pages get a boost, OCR scans from archive.org a penalty, and dated documents a mild recency
# boost: 1 + RECENCY_BOOST * 0.5 ** (age_years / RECENCY_HALF_LIFE_YEARS).
SOURCE_PRIOR = {"gobierno_aw": 2.0}  # 1.5 until the full 24ora index (news tripled to 64k passages)
ARCHIVE_PRIOR = 0.75
HUB_PRIOR, HUB_TITLES = 0.5, {"home"}  # navigation pages (gobierno.aw "Home") match everything weakly
RECENCY_BOOST, RECENCY_HALF_LIFE_YEARS = 0.10, 5.0


def is_archive(p):
    return (p.get("source") or "").startswith("archive")


def prior(p, today=None):
    w = SOURCE_PRIOR.get(p.get("source"), 1.0) * (ARCHIVE_PRIOR if is_archive(p) else 1.0)
    if (p.get("title") or "").strip().lower() in HUB_TITLES:
        w *= HUB_PRIOR
    if p.get("date"):
        try:
            age = (today or time.time()) - time.mktime(time.strptime(p["date"][:10], "%Y-%m-%d"))
            w *= 1 + RECENCY_BOOST * 0.5 ** (max(age, 0) / (365.25 * 86400) / RECENCY_HALF_LIFE_YEARS)
        except ValueError:
            pass
    return w
# Prefixes for models trained with them (asymmetric retrieval).
QUERY_PREFIX = {"intfloat/multilingual-e5-base": "query: ", "intfloat/multilingual-e5-large": "query: "}
PASSAGE_PREFIX = {"intfloat/multilingual-e5-base": "passage: ", "intfloat/multilingual-e5-large": "passage: "}

_TOKEN = re.compile(r"\w+")


def fold(text):
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text):
    return _TOKEN.findall(fold(text))


def chunk(text):
    """Pack paragraphs into ~CHUNK_WORDS-word passages; cut paragraphs longer than MAX_WORDS into windows."""
    out, cur = [], []
    for para in (p.split() for p in text.split("\n") if p.strip()):
        while len(para) > MAX_WORDS:
            if cur:
                out.append(cur)
                cur = []
            out.append(para[:CHUNK_WORDS])
            para = para[CHUNK_WORDS:]
        if cur and len(cur) + len(para) > MAX_WORDS:
            out.append(cur)
            cur = []
        cur = cur + para
        if len(cur) >= CHUNK_WORDS:
            out.append(cur)
            cur = []
    if cur:
        if out and len(cur) < MIN_WORDS * 3 and len(out[-1]) + len(cur) <= MAX_WORDS + 50:
            out[-1] = out[-1] + cur
        else:
            out.append(cur)
    return [" ".join(c) for c in out if len(c) >= MIN_WORDS]


def load_embedder(name, device):
    import torch
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name, device=device)
    return model.to(torch.bfloat16) if str(device).startswith("cuda") else model


def encode(model, name, texts, query=False, batch_size=16):
    pre = (QUERY_PREFIX if query else PASSAGE_PREFIX).get(name, "")
    emb = model.encode([pre + t for t in texts], batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=len(texts) > 200)
    return emb.astype(np.float32)


def read_docs(paths):
    for path in paths:
        if not Path(path).exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if len(d.get("text", "").split()) >= MIN_WORDS:
                    yield d


def build(args):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    passages = []
    for d in read_docs(args.docs):
        if args.domains and d.get("domain") not in args.domains:
            continue
        title = (d.get("title") or "").strip()
        crumbs = [c for c in (d.get("breadcrumb") or []) if c not in ("Home", title)]
        if crumbs:
            title = f"{title} ({' > '.join(crumbs)})"
        for i, text in enumerate(chunk(d["text"])):
            passages.append({
                "doc_id": d.get("id"), "chunk": i, "title": title, "text": text, "url": d.get("url"),
                "source": d.get("source"), "domain": d.get("domain"), "orthography": d.get("orthography"),
                "date": (d.get("date") or "")[:10] or None, "categories": d.get("categories") or [],
                "key": hashlib.sha1(f"{title}\n{text}".encode()).hexdigest()})
    print(f"{len(passages)} passages from {len({(p['source'], p['doc_id']) for p in passages})} documents")

    old = {}
    meta_path, emb_path, pas_path = INDEX_DIR / "meta.json", INDEX_DIR / "emb.npy", INDEX_DIR / "passages.jsonl"
    if not args.full and meta_path.exists() and json.loads(meta_path.read_text()).get("model") == args.model:
        old_emb = np.load(emb_path)
        with open(pas_path, encoding="utf-8") as f:
            old = {json.loads(l)["key"]: old_emb[i] for i, l in enumerate(f)}
    todo = [i for i, p in enumerate(passages) if p["key"] not in old]
    print(f"reusing {len(passages) - len(todo)} embeddings, embedding {len(todo)} new passages with {args.model}")
    emb = np.zeros((len(passages), 0), dtype=np.float16)
    if todo:
        model = load_embedder(args.model, args.device)
        t = time.time()
        new = encode(model, args.model, [f"{passages[i]['title']}\n{passages[i]['text']}" for i in todo], batch_size=args.batch)
        print(f"embedded {len(todo)} passages in {time.time() - t:.0f} s")
        dim = new.shape[1]
    else:
        dim = len(next(iter(old.values())))
    emb = np.zeros((len(passages), dim), dtype=np.float16)
    for i, p in enumerate(passages):
        if p["key"] in old:
            emb[i] = old[p["key"]]
    if todo:
        emb[todo] = new.astype(np.float16)
    np.save(emb_path, emb)
    with open(pas_path, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    counts = {}
    for p in passages:
        counts[p["domain"]] = counts.get(p["domain"], 0) + 1
    meta_path.write_text(json.dumps({
        "model": args.model, "dim": dim, "passages": len(passages),
        "documents": len({(p["source"], p["doc_id"]) for p in passages}), "passages_by_domain": counts,
        "built": time.strftime("%Y-%m-%d %H:%M:%S"), "chunk_words": CHUNK_WORDS}, indent=1))
    print(f"wrote {INDEX_DIR} ({counts})")


class SearchIndex:
    """Loads data/index and answers hybrid queries. `embedder` is a loaded SentenceTransformer (or None to load)."""

    def __init__(self, index_dir=INDEX_DIR, embedder=None, device="cpu"):
        from rank_bm25 import BM25Okapi
        index_dir = Path(index_dir)
        self.meta = json.loads((index_dir / "meta.json").read_text())
        self.model_name = self.meta["model"]
        with open(index_dir / "passages.jsonl", encoding="utf-8") as f:
            self.passages = [json.loads(l) for l in f]
        self.emb = np.load(index_dir / "emb.npy").astype(np.float32)
        self.bm25 = BM25Okapi([tokenize(f"{p['title']} {p['text']}") for p in self.passages])
        self.embedder = embedder or load_embedder(self.model_name, device)
        self.domains = sorted({p["domain"] for p in self.passages if p["domain"]})
        self.prior = np.array([prior(p) for p in self.passages])

    def _mask(self, domain=None, orthography=None, date_from=None, date_to=None, source=None, archive=None):
        def ok(p):
            if archive is not None and is_archive(p) != archive:
                return False
            if source and p["source"] not in ([source] if isinstance(source, str) else source):
                return False
            if domain and p["domain"] not in ([domain] if isinstance(domain, str) else domain):
                return False
            if orthography and p["orthography"] not in ([orthography] if isinstance(orthography, str) else orthography):
                return False
            if p["date"] and ((date_from and p["date"] < date_from) or (date_to and p["date"] > date_to)):
                return False
            return True
        return np.array([ok(p) for p in self.passages], dtype=bool)

    def search(self, query, k=10, bm25_query=None, filters=None, one_per_doc=True):
        """Return the top-k passages (dicts with title, text, url, source, domain, date, score, ranks).

        `bm25_query` is the text used for keyword matching (e.g. a Papiamento translation of an English query);
        the dense side always uses `query`. With one_per_doc, only the best passage of each document is returned."""
        mask = self._mask(**(filters or {}))
        if not mask.any():
            return []
        q = encode(self.embedder, self.model_name, [query], query=True)[0]
        dense = self.emb @ q
        sparse = self.bm25.get_scores(tokenize(bm25_query or query))
        fused = np.zeros(len(self.passages))
        ranks = {}
        for name, scores in (("dense", dense), ("bm25", sparse)):
            s = np.where(mask, scores, -np.inf)
            top = np.argsort(-s)[:CANDIDATES]
            top = top[np.isfinite(s[top]) & ((s[top] > 0) if name == "bm25" else True)]
            for r, i in enumerate(top):
                fused[i] += 1.0 / (RRF_K + r + 1)
                ranks.setdefault(int(i), {})[name] = r + 1
        fused *= self.prior  # source / recency priors (zero stays zero)
        best, seen = [], set()
        for i in np.argsort(-fused):
            if fused[i] <= 0 or len(best) == k:
                break
            doc = (self.passages[i]["source"], self.passages[i]["doc_id"])
            if one_per_doc and doc in seen:
                continue
            seen.add(doc)
            best.append(i)
        return [{**{f: self.passages[i][f] for f in ("title", "text", "url", "source", "domain", "orthography", "date")},
                 "score": float(fused[i]), "dense_sim": float(dense[i]), "ranks": ranks.get(int(i), {}),
                 "archive": is_archive(self.passages[i])} for i in best]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--docs", nargs="+", default=[str(p) for p in DOCS])
    b.add_argument("--model", default=DEFAULT_EMBEDDER)
    b.add_argument("--device", default=None)
    b.add_argument("--batch", type=int, default=16)
    b.add_argument("--full", action="store_true", help="re-embed everything")
    b.add_argument("--domains", nargs="+", help="index only these domains (e.g. government culture), to build in stages")
    q = sub.add_parser("query")
    q.add_argument("text")
    q.add_argument("--k", type=int, default=5)
    q.add_argument("--domain")
    q.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.cmd == "build":
        if args.device is None:
            import torch
            args.device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 3 * 2**30 else "cpu"
        build(args)
    else:
        idx = SearchIndex(device=args.device)
        for r in idx.search(args.text, args.k, filters={"domain": args.domain} if args.domain else None):
            print(f"{r['score']:.4f} {r['ranks']} [{r['domain']}/{r['orthography']} {r['date'] or ''}] {r['title']}\n   {r['url']}\n   {r['text'][:200]}\n")


if __name__ == "__main__":
    main()
