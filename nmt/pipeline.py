"""PapiamentoToolkit: translation (eng<->pap), topic categorization and sentiment behind one class.

    from nmt.pipeline import PapiamentoToolkit      # from the repo root
    kit = PapiamentoToolkit()
    kit.translate("Bon dia, con ta bai?", "pap", "eng")
    kit.topic("Gobierno a anuncia un proyecto nobo pa ...")
    kit.sentiment("Mi ta hopi contento cu e servicio.")
    kit.search("how do I apply for a study grant", k=5, filters={"domain": "government"})
    kit.spelling("E komunikashon ku e pueblo")      # Curaçao -> Aruban spelling
    kit.lookup("school")                            # English <-> Papiamento words

Models load lazily on first use and stay loaded. Paths come from arguments or environment variables:
    TRANSLATOR_PATH  NLLB folder or hub id   (default: checkpoints/mvp_translator, else facebook/nllb-200-distilled-600M)
    TRANSLATOR_PAP2EN_PATH  pap->eng model    (default: TRANSLATOR_PATH)
    TRANSLATOR_EN2PAP_PATH  eng->pap model    (default: checkpoints/round2b/final if present, else TRANSLATOR_PATH);
                     on a GPU with less than TWO_TRANSLATORS_MIN_FREE_GB free, the pap->eng model serves both directions
    TOPIC_PATH       topic classifier folder (default: checkpoints/mvp_topic)
    SENTIMENT_MODEL  English sentiment model (default: cardiffnlp/twitter-roberta-base-sentiment-latest)
    SEARCH_INDEX     search index folder     (default: data/index, built by nmt/search_index.py)
    PAP_DEVICE       "cuda" or "cpu" to override the automatic choice

The device is the GPU when it has at least MIN_FREE_GPU_GB free when the toolkit is created, else the CPU.
On the GPU the models run in bf16; on the CPU in fp32.
"""
import os
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "nmt") not in sys.path:
    sys.path.insert(0, str(ROOT / "nmt"))  # sibling modules (search_index, education) when imported as nmt.pipeline
LANG = {"eng": "eng_Latn", "pap": "pap_Latn"}
FALLBACK_TRANSLATOR = "facebook/nllb-200-distilled-600M"
DEFAULT_SENTIMENT = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MIN_FREE_GPU_GB = 4.0
TWO_TRANSLATORS_MIN_FREE_GB = 4.0  # a second NLLB-600M needs ~1.2 GB in bf16
TOPIC_TEXT_TOKENS = 400  # body tokens after the title; must match nmt/train_classifier.py

GLOTLID = ROOT / "models" / "glotlid" / "model.bin"
SNIPPET_WORDS = 60
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def default_translator_path():
    if os.environ.get("TRANSLATOR_PATH"):
        return os.environ["TRANSLATOR_PATH"]
    local = ROOT / "checkpoints" / "mvp_translator"
    return str(local) if (local / "config.json").exists() else FALLBACK_TRANSLATOR


def default_en2pap_path():
    """eng->pap model: TRANSLATOR_EN2PAP_PATH, else checkpoints/round2b/final if present, else None (use pap->eng model)."""
    if os.environ.get("TRANSLATOR_EN2PAP_PATH"):
        return os.environ["TRANSLATOR_EN2PAP_PATH"]
    if os.environ.get("TRANSLATOR_PATH"):  # an explicit single translator serves both directions
        return None
    local = ROOT / "checkpoints" / "round2b" / "final"
    return str(local) if (local / "config.json").exists() else None


def default_topic_path():
    return os.environ.get("TOPIC_PATH") or str(ROOT / "checkpoints" / "mvp_topic")


def pick_device():
    if os.environ.get("PAP_DEVICE"):
        return os.environ["PAP_DEVICE"]
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free / 2**30 >= MIN_FREE_GPU_GB:
            return "cuda"
    return "cpu"


def split_sentences(text):
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def topic_input(title, text, tokenizer):
    """Title plus the first TOPIC_TEXT_TOKENS tokens of the body, as used in training and inference."""
    body_ids = tokenizer(text or "", add_special_tokens=False, truncation=True, max_length=TOPIC_TEXT_TOKENS)["input_ids"]
    body = tokenizer.decode(body_ids)
    return f"{title.strip()}. {body}" if title and title.strip() else body


class PapiamentoToolkit:
    def __init__(self, translator_path=None, topic_path=None, sentiment_model=None, device=None, beams=4,
                 pap2eng_path=None, eng2pap_path=None):
        """translator_path sets one model for both directions; pap2eng_path / eng2pap_path set each direction."""
        pap2eng = pap2eng_path or translator_path or os.environ.get("TRANSLATOR_PAP2EN_PATH") or default_translator_path()
        eng2pap = eng2pap_path or (None if translator_path else default_en2pap_path()) or pap2eng
        self.topic_path = topic_path or default_topic_path()
        self.sentiment_model = sentiment_model or os.environ.get("SENTIMENT_MODEL") or DEFAULT_SENTIMENT
        self.device = device or pick_device()
        self.dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.translator_note = ""
        if eng2pap != pap2eng and self.device.startswith("cuda") and not eng2pap_path:
            free = torch.cuda.mem_get_info()[0] / 2**30
            if free < TWO_TRANSLATORS_MIN_FREE_GB:
                self.translator_note = f"single translator: only {free:.1f} GB GPU memory free"
                eng2pap = pap2eng
        self.translator_paths = {("pap", "eng"): pap2eng, ("eng", "pap"): eng2pap}
        self.translator_path = pap2eng  # backwards compatible
        self.beams = beams
        self.index_path = os.environ.get("SEARCH_INDEX") or str(ROOT / "data" / "index")
        self._mt = {}  # path -> (tokenizer, model); one copy when both directions share a model
        self._topic = self._sent = self._index = self._lid = self._speller = self._lexicon = None

    # ---- loading -------------------------------------------------------------------------------
    def _load(self, cls, path):
        tok = AutoTokenizer.from_pretrained(path)
        model = cls.from_pretrained(path, dtype=self.dtype).to(self.device).eval()
        return tok, model

    def _translator(self, src="pap", tgt="eng"):
        path = self.translator_paths[(src, tgt)]
        if path not in self._mt:
            self._mt[path] = self._load(AutoModelForSeq2SeqLM, path)
        return self._mt[path]

    def _topic_model(self):
        if self._topic is None:
            if not (Path(self.topic_path) / "config.json").exists():
                raise FileNotFoundError(f"No topic classifier at {self.topic_path}; train it with nmt/train_classifier.py")
            self._topic = self._load(AutoModelForSequenceClassification, self.topic_path)
        return self._topic

    def _sentiment_model(self):
        if self._sent is None:
            self._sent = self._load(AutoModelForSequenceClassification, self.sentiment_model)
        return self._sent

    def has_topic_model(self):
        return (Path(self.topic_path) / "config.json").exists()

    def has_search_index(self):
        return (Path(self.index_path) / "meta.json").exists()

    def load_all(self):
        """Load every available model now (the app calls this at start-up)."""
        self._translator("pap", "eng")
        self._translator("eng", "pap")
        self._sentiment_model()
        if self.has_topic_model():
            self._topic_model()
        if self.has_search_index():
            self._search_index()
        return self

    # ---- translation ---------------------------------------------------------------------------
    @torch.inference_mode()
    def translate_batch(self, sentences, src, tgt, batch_size=16):
        tok, model = self._translator(src, tgt)
        tok.src_lang = LANG[src]
        bos = tok.convert_tokens_to_ids(LANG[tgt])
        out = []
        for i in range(0, len(sentences), batch_size):
            batch = tok(sentences[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            gen = model.generate(**batch.to(self.device), forced_bos_token_id=bos, num_beams=self.beams, max_length=256)
            out += tok.batch_decode(gen, skip_special_tokens=True)
        return out

    def translate(self, text, src="pap", tgt="eng", aruban_spelling=True, details=False):
        """Translate text of any length: it is split into sentences, translated in batches, and rejoined by line.

        When tgt is "pap" and aruban_spelling is True (default), the output goes through the Curaçao->Aruban spelling
        converter (nmt/education.py; only out-of-lexicon words are changed, and only into AB 2018 lexicon words).
        Returns the text, or with details=True a dict {"text", "raw" (model output), "changes" (converter changes)}.
        """
        if src not in LANG or tgt not in LANG or src == tgt:
            raise ValueError(f"src/tgt must be two different codes from {list(LANG)}")
        out_lines = []
        for line in text.strip().split("\n"):
            sents = split_sentences(line)
            out_lines.append(" ".join(self.translate_batch(sents, src, tgt)) if sents else "")
        raw = "\n".join(out_lines)
        final, changes = raw, []
        if tgt == "pap" and aruban_spelling:
            conv = self.spelling(raw)
            final, changes = conv["text"], conv["changes"]
        return {"text": final, "raw": raw, "changes": changes} if details else final

    # ---- classification ------------------------------------------------------------------------
    @torch.inference_mode()
    def _classify(self, tok, model, texts, max_length=512):
        batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(self.device)
        probs = model(**batch).logits.float().softmax(-1).cpu()
        return probs

    def topic(self, text, title=""):
        """Return {"label", "scores": {label: prob}} for a Papiamento news text (title optional)."""
        tok, model = self._topic_model()
        probs = self._classify(tok, model, [topic_input(title, text, tok)])[0]
        scores = {model.config.id2label[i]: float(p) for i, p in enumerate(probs)}
        scores = dict(sorted(scores.items(), key=lambda kv: -kv[1]))
        return {"label": next(iter(scores)), "scores": scores}

    def sentiment(self, text, lang="pap"):
        """Translate Papiamento to English (lang="pap") and classify it as positive / neutral / negative.

        Long text is classified per sentence and the probabilities are averaged.
        Returns {"label", "scores": {label: prob}, "english": str}.
        """
        english = self.translate(text, "pap", "eng") if lang == "pap" else text
        sents = split_sentences(english) or [english]
        tok, model = self._sentiment_model()
        probs = torch.cat([self._classify(tok, model, sents[i : i + 32]) for i in range(0, len(sents), 32)]).mean(0)
        scores = {model.config.id2label[i].lower(): float(p) for i, p in enumerate(probs)}
        scores = dict(sorted(scores.items(), key=lambda kv: -kv[1]))
        return {"label": next(iter(scores)), "scores": scores, "english": english}

    # ---- search ----------------------------------------------------------------------------------
    def _search_index(self):
        if self._index is None:
            from search_index import SearchIndex
            if not self.has_search_index():
                raise FileNotFoundError(f"No search index at {self.index_path}; build it with nmt/search_index.py build")
            self._index = SearchIndex(self.index_path, device=self.device)
        return self._index

    def detect_language(self, text):
        """'eng', 'pap' or 'other' (GlotLID when models/glotlid/model.bin exists, else a small heuristic)."""
        if self._lid is None:
            try:
                import fasttext
                self._lid = fasttext.load_model(str(GLOTLID))
            except Exception:
                self._lid = False
        clean = " ".join(text.split())
        if self._lid:
            label = self._lid.f.multilinePredict([clean], 1, 0.0, "replace")[0][0][0].replace("__label__", "")
            return {"eng_Latn": "eng", "pap_Latn": "pap"}.get(label, "other")
        words = set(clean.lower().split())
        return "pap" if words & {"di", "ta", "e", "cu", "ku", "pa", "y", "i", "na", "den"} else "eng"

    def search(self, query, k=10, filters=None, translate_results=False, query_lang="auto"):
        """Hybrid search over government / culture / news passages. The query may be English or Papiamento.

        filters: {"domain": "government"|"culture"|"education"|"news"|... or a list, "source": "gobierno_aw"|"news_24ora"|..., "orthography": "aw"|"cw"|..., "date_from": "YYYY-MM-DD",
                  "date_to": "YYYY-MM-DD"}. An English query is also translated to Papiamento for the keyword (BM25) side.
        Returns a list of dicts: title, text, snippet, url, source, domain, orthography, date, score, ranks,
        query_lang, keyword_query, and english (snippet translated to English) when translate_results is True.
        """
        index = self._search_index()
        lang = self.detect_language(query) if query_lang == "auto" else query_lang
        keyword_query = query
        if lang == "eng":  # NLLB writes mostly Curaçao spelling; add the Aruban spelling of the translation for BM25
            tr = self.translate(query, "eng", "pap", details=True)  # keep the raw (often Curaçao) form for cw docs too
            keyword_query = tr["text"] if tr["text"] == tr["raw"] else f"{tr['raw']} / {tr['text']}"
        results = index.search(query, k=k, bm25_query=keyword_query, filters=filters)
        for r in results:
            words = r["text"].split()
            r["snippet"] = " ".join(words[:SNIPPET_WORDS]) + (" …" if len(words) > SNIPPET_WORDS else "")
            r["query_lang"], r["keyword_query"] = lang, keyword_query
            if translate_results:
                r["english"] = self.translate(r["snippet"].rstrip(" …"), "pap", "eng")
        return results

    def search_grouped(self, query, k=5, filters=None, translate_results=False, k_archive=3):
        """search() split into {"main": current sources, "archive": archive.org scans} (separate rankings)."""
        f = dict(filters or {})
        return {"main": self.search(query, k, dict(f, archive=False), translate_results),
                "archive": self.search(query, k_archive, dict(f, archive=True), translate_results) if k_archive else []}

    # ---- education ---------------------------------------------------------------------------------
    def spelling(self, text):
        """Curaçao -> Aruban spelling: {"text", "changes", "suggestions"} (see nmt/education.py)."""
        if self._speller is None:
            from education import SpellingConverter
            self._speller = SpellingConverter()
        return self._speller.convert(text)

    def lookup(self, word, limit=25):
        """English <-> Aruban Papiamento word lookup (ARUBAGOV33 lexicon; English glosses are machine drafts)."""
        if self._lexicon is None:
            from education import Lexicon
            self._lexicon = Lexicon()
        return self._lexicon.lookup(word, limit)

    def describe(self):
        return {
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
            "translator_pap2eng": self.translator_paths[("pap", "eng")],
            "translator_eng2pap": self.translator_paths[("eng", "pap")],
            "translator_note": self.translator_note or None,
            "topic": self.topic_path if self.has_topic_model() else None,
            "sentiment": self.sentiment_model,
            "search_index": self.index_path if self.has_search_index() else None,
        }
