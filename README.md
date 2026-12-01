# Papiamento-ML

Open language tools for **Papiamento**, with a focus on the **Aruban** variety and spelling
(`cu`, `con`, `-cion`, `y`), as opposed to the Curaçao/Bonaire spelling (`ku`, `kon`, `-shon`, `i`)
that dominates most public corpora.

It is meant for education and for searching Aruban cultural and government information.
The MVP has these capabilities behind one Python class and one local demo app:

| Capability | How it works (MVP) | Model |
|---|---|---|
| **Translation** eng ↔ pap | NLLB-200 fine-tuned on Papiamento pairs, both directions in one model | `checkpoints/mvp_translator` (falls back to `facebook/nllb-200-distilled-600M`) |
| **Topic categorization** | Glot500 encoder fine-tuned on local news site categories (10 labels) | `checkpoints/mvp_topic` |
| **Sentiment** | Translate pap → eng, then an off-the-shelf English sentiment model (positive / neutral / negative). No Papiamento sentiment data exists yet. | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| **Search** (English or Papiamento queries) | Hybrid BM25 + dense retrieval over government, culture and news passages, fused with reciprocal rank fusion; English queries are also translated for the keyword side; results can be translated to English | `intfloat/multilingual-e5-base` (chosen by benchmark, below) |
| **Spelling** | Curaçao/Bonaire → Aruban spelling. Native-speaker rulings in `data/rulings/native_rulings.tsv` come first (e.g. "sera conoci" stays); words already in the AB 2018 lexicon, acronyms and abbreviations are never changed; other words are converted (variant list, then spelling rules) only into a form that is in the lexicon. On by default for every eng→pap translation (`aruban_spelling=True`); the raw model output stays available | ARUBAGOV33 word lists |
| **Words** | English ↔ Aruban Papiamento word lookup | ARUBAGOV33 lexicon |

Roadmap: [milestones and issues](https://github.com/ManoloTonto1/Papiamento-ML/milestones). Architecture: [`docs/architecture.md`](docs/architecture.md). Plan for the LLM phase: [`docs/llm-plan.md`](docs/llm-plan.md).

## What changed in 2026

The 2022 version was a Keras LSTM trained from scratch on about 800 sentence pairs (see [Legacy](#legacy-2022)).
That is far too little data to learn a language from zero, so in 2026 the project was rebuilt around
pretrained multilingual models and a much larger, cleaner Aruban dataset:

1. **Fine-tune instead of training from scratch.** Meta's NLLB-200 (600M) already knows some Papiamento. It was
   fine-tuned in stages: 200k mined pairs, filtered from 1M by dual cross-entropy scoring, then clean corpora plus
   the original hand-made pairs. FLORES-200 pap→eng went from 43.8 to 49.1 BLEU.
2. **Aruban spelling as a first-class goal.** Public Papiamento text is mostly Curaçao spelling (`ku`, `kon`, `wesu`).
   A Curaçao→Aruban converter built on the official AB 2018 no. 68 word list (via the ARUBAGOV33 open data), plus
   native-speaker rulings, converts output and training targets. Round 2b writes Aruban natively: 86% of its FLORES
   output tokens are in the official lexicon, against 78% for the first model.
3. **Fresh Aruban data.** New API-based scrapers ([papiamento-web-scraper](https://github.com/ManoloTonto1/papiamento-web-scraper))
   for a local news site, gobierno.aw and the archive.org collections of the Biblioteca Nacional Aruba. Cleaned,
   language-identified and deduplicated: 33k documents, 1.05M Aruban sentences, 23M words. A larger newspaper
   download is in progress. Copyrighted text stays local and is never committed.
4. **Honest evaluation.** The original test set is 97% single words, so FLORES-200 (sentence level), a
   calendar-and-number check, an Aruban lexicon rate and SIB-200 were added. 23% of the original test items share a
   side with a training pair, which is noted next to those scores.
5. **More than translation.** Topic classification (Glot500), sentiment (via translation, a stopgap), hybrid
   BM25 + embedding search over government, news and culture text, and word lookup, all behind one Python class
   and a local demo app.
6. **Release preparation.** Model and dataset cards, a license audit and a guarded upload script are in [`hf/`](hf/).
   Releases wait on clean retrains and on permission from rights holders; see the milestones.

What is still missing: a native-checked Aruban sentence test set, real Papiamento sentiment data, Dutch↔Papiamento
translation, and the LLM phase. All of it is tracked in the issues.

## Data files

Data is not in git. `nmt/prepare_own_data.py` rebuilds `data/splits/{train,dev,test}.tsv` from `legacy/data.txt` and
`legacy/test.txt` (the 2022 pairs; low quality, kept as a legacy metric only and not released). FLORES-200 (`openlanguagedata/flores_plus`) and SIB-200 (`Davlan/sib200`) come from the Hugging Face Hub
and are saved as `data/splits/flores_{dev,devtest}.tsv` and `data/splits/sib200_pap_{train,dev,test}.tsv`. Scraped
corpora go to `data/raw/`, `data/processed/` and `data/mono/` (all git-ignored). The publishable Aruban pairs
dataset will be released on Hugging Face (`hf/dataset/`).

## Setup

Needs Python 3.11+ and, for training, an NVIDIA GPU (developed on an 8 GB RTX 4070 laptop GPU).
Inference runs on the CPU too.

```bash
uv venv .venv
# install torch for your CUDA version first if the default wheel does not match, e.g.
# uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu132
uv pip install --python .venv/bin/python -r requirements.txt
```

Models are downloaded from the Hugging Face Hub on first use.

## Run the demo app

```bash
.venv/bin/python app/app.py                 # http://127.0.0.1:7860
.venv/bin/python app/app.py --port 7861     # another port
.venv/bin/python app/app.py --device cpu    # force CPU
.venv/bin/python app/app.py --share         # public gradio.live link (off by default)
```

Tabs: **Search** (source and spelling filters, clickable source links, optional English translation of results) ·
**Translate** (direction toggle) · **Topic** · **Sentiment** · **Analyse article** (topic and sentiment of a pasted
Papiamento article) · **Spelling** (Curaçao → Aruban) · **Words** (lexicon lookup).
Models load once at start-up, on the GPU in bf16 when at least 4 GB is free, else on the CPU in fp32.
If `checkpoints/mvp_topic` or `data/index` does not exist yet, those tabs say so.

Feedback: the Search, Translate, Spelling and Words tabs have 👍 / 👎 / "Correct it" (correct Aruban text + note).
Every click appends one line to `data/feedback/feedback.jsonl` (timestamp, tab, input, output, model per direction,
rating, correction, note); the **Feedback** tab lists recent entries and exports CSV. `data/feedback/` is git-ignored;
`PAP_FEEDBACK_PATH` overrides the file.

Settings (environment variables):

| Variable | Default |
|---|---|
| `TRANSLATOR_PATH` | `checkpoints/mvp_translator` if present, else `facebook/nllb-200-distilled-600M` |
| `TRANSLATOR_PAP2EN_PATH` | `TRANSLATOR_PATH` (pap→eng model) |
| `TRANSLATOR_EN2PAP_PATH` | `checkpoints/round2b/final` if present, else `TRANSLATOR_PATH`; on a GPU with < 4 GB free the pap→eng model serves both directions |
| `TOPIC_PATH` | `checkpoints/mvp_topic` |
| `SENTIMENT_MODEL` | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| `SEARCH_INDEX` | `data/index` |
| `PAP_DEVICE` | automatic (`cuda` when free, else `cpu`) |

## Local web app (Docker): translate, rate, review

```bash
make up            # = mkdir -p review/answers && docker compose up --build -d
# open http://localhost:3000
```

- **Translate**: English ↔ Papiamento with language detection. Mark each result correct or needs a fix and type the right translation.
- **Review**: the native-speaker review tasks from `review/` (issue #40), one item at a time with progress bars.
- **My feedback**: everything you rated.

The UI is a Next.js app in `web/` (port 3000) that proxies `/api/*` to the Python translator service (port 8000).
Answers and ratings are stored in MongoDB (in the same compose file) and written to `review/answers/` after every
save. `make review-import` shows what they would change; `make review-import APPLY=1` writes them into the data
(corrections go to `data/rulings/native_corrections.tsv`, evaluation only). The first start downloads both models
(~5 GB) into a Docker volume; the Review tab works while they load. CPU by default (a few seconds per sentence);
NVIDIA GPU: `docker compose -f compose.yaml -f compose.gpu.yaml up --build -d`. Stop with `make down`.

## Use it from Python

```python
from nmt.pipeline import PapiamentoToolkit   # run from the repo root

kit = PapiamentoToolkit()
kit.translate("Bon dia, con ta bai?", src="pap", tgt="eng")
kit.translate("The airport recorded two million passengers.", src="eng", tgt="pap")   # Aruban spelling by default
kit.translate("It is completely necessary.", "eng", "pap", details=True)  # {"text", "raw", "changes"}
kit.topic("Minister a presenta e presupuesto na Parlamento.")   # {"label": ..., "scores": {...}}
kit.sentiment("Mi ta hopi contento cu e servicio.")             # {"label", "scores", "english"}
kit.search("how do I apply for a study grant", k=5,
           filters={"domain": "government"}, translate_results=True) # [{title, snippet, url, source, date, score, english}, ...]
kit.spelling("E muchanan ta bai skol kada dia.")                # {"text": "E muchanan ta bay scol cada dia.", "changes": [...]}
kit.lookup("school")                                            # [{"english": "school", "papiamento": "scol", ...}, ...]
```

Tests for the spelling converter: `.venv/bin/python -m unittest tests/test_education.py -v`

Command line:

```bash
.venv/bin/python nmt/sentiment.py "Mi ta hopi contento cu e servicio."
.venv/bin/python nmt/search_index.py query "historia di Aruba" --k 5
.venv/bin/python nmt/education.py spell "E komunikashon ku e pueblo ta importante."
.venv/bin/python nmt/education.py lookup school
```

## Training pipeline

All scripts are in `nmt/` and run from the repo root. In order:

| Step | Script | What it does |
|---|---|---|
| 1 | `../papiamento-web-scraper/*.py` | Scrape a local news site, gobierno.aw pages and archive.org text into `data/raw/` |
| 2 | `nmt/prepare_own_data.py` | Hand-made eng–pap pairs → `data/splits/{train,dev,test}.tsv` |
| 3 | `nmt/align_gobierno.py` | Align gobierno.aw Papiamento pages with their English/Dutch twins → parallel pairs |
| 4 | `nmt/build_aruba_lexicon.py` | eng–pap word pairs from the ARUBAGOV33 open dataset |
| 5 | `nmt/clean_mono.py` | Clean monolingual text, split into Aruban / Curaçao spelling → `data/mono/` |
| 6 | `nmt/build_dataset.py` | Build `stage1_raw.tsv` (mined OPUS NLLB pairs) and `stage2.tsv` (clean corpora + own data); held-out sets are removed |
| 7 | `nmt/score_pairs.py` | Dual conditional cross-entropy filtering of the mined pairs → `stage1.tsv` |
| 8 | `nmt/train.py` | Fine-tune NLLB-200: stage 1 on filtered mined data, stage 2 on clean data |
| 9 | `nmt/evaluate.py` | BLEU / chrF++ in both directions on a held-out test file |
| 10 | `nmt/select_aruba_candidates.py` | Pick everyday Aruban sentences for a human-verified test set |
| 11 | `nmt/train_classifier.py` | Topic classifier on local news site categories → `checkpoints/mvp_topic` |
| 12 | `nmt/train_sib200.py` | SIB-200 Papiamento topic benchmark (separate head, standard labels) |
| 13 | `nmt/sentiment.py --eval data/splits/sentiment_smoke.tsv` | Sentiment smoke test |
| 14 | `nmt/embed_benchmark.py` | Pick the search embedding model (FLORES pap↔eng retrieval) |
| 15 | `nmt/search_index.py build` | Chunk `data/mono/docs_*.jsonl` into ~250-word passages, embed → `data/index/`. Re-run as scrapes grow: unchanged passages keep their embeddings |

`nmt/pipeline.py` holds `PapiamentoToolkit`, used by the app and by later work; `nmt/education.py` holds the
spelling converter and lexicon lookup.

## Data sources and licences

| Source | Used for | Licence / status |
|---|---|---|
| OPUS: NLLB (mined), Tatoeba, translatewiki, wikimedia, QED | Translation training | Per-corpus OPUS licences; NLLB mined data is noisy and mostly Curaçao spelling |
| FLORES-200 (`pap_Latn`) | Translation benchmark | CC BY-SA 4.0 |
| SIB-200 (`pap_Latn`) | Topic benchmark (zero-shot) | CC BY-SA 4.0 |
| ARUBAGOV33/papiamento | Aruban lexicon, spelling variants, word list | CC BY 4.0, "Papiamento Open Data contributors, https://github.com/ARUBAGOV33/papiamento" |
| gobierno.aw | Aligned parallel text, search index | Government website; used locally for research |
| local news site | Topic classifier, monolingual text, app examples | Copyrighted news. **Local only** |
| archive.org scans (newspapers, magazines) | Monolingual text | Mixed rights. **Local only** |

**Never commit scraped news or newspaper text.** `data/raw/`, `data/processed/`, `data/mono/`,
`data/index/`, `checkpoints/` and `models/` are in `.gitignore`; keep it that way. Only code, small hand-made files
(such as `data/splits/sentiment_smoke.tsv`) and results summaries belong in git.

## Results

Numbers below are on held-out data the models never saw in training.

### Translation (`nmt/evaluate.py`)

| Model | Test set | pap→eng BLEU / chrF++ | eng→pap BLEU / chrF++ |
|---|---|---|---|
| `facebook/nllb-200-distilled-600M` (base) | own test (`data/splits/test.tsv`) | 12.8 / 42.7 | 15.8 / 37.2 |
| `checkpoints/mvp_translator` | own test | 26.5 / 48.3 | 25.7 / 46.2 |
| `facebook/nllb-200-distilled-600M` (base) | FLORES-200 devtest | 43.8 / 65.1 | 25.5 / 51.0 |
| `checkpoints/mvp_translator` | FLORES-200 devtest | 49.1 / 69.4 | 26.0 / 52.2 |
| `checkpoints/round2b/final` | own test | 19.8 / 46.7 | 33.1 / 47.4 |
| `checkpoints/round2b/final` | FLORES-200 devtest | 49.4 / 69.8 | 17.6 / 46.5 |

The app uses `round2b` for eng→pap and `mvp_translator` for pap→eng. `round2b` continues from the MVP for one
epoch on Aruban-spelling targets (all mined and clean pairs passed through the spelling converter), calendar and
number pairs from the AB 2018 calendar list, filtered gobierno.aw pairs, and a 20k sample of the mined data with
mispaired or missing weekdays removed. On a 25-item calendar and number check its exact-match rate is 68%
(MVP: 8%), and it writes Aruban spelling without the converter (86.4% of FLORES output tokens in the AB 2018
lexicon, MVP 78.3%). Its lower FLORES eng→pap score comes from FLORES's Curaçao-spelling references.

**Overlap in the own split.** No train pair is identical to a dev or test pair, but 83 of the 391 train pairs
share one side (usually the English word) with a test item, which touches 69 of the 300 test items (23%), and 23
share one side with a dev item (20 of 100). Typical case: train "altogether → tur hunto", test "altogether → en
todo". Own-test scores are somewhat optimistic for those items. FLORES has no such overlap.

The own test set is 300 items, 97% of them one to three words, so read it as a word-level check. FLORES-200
devtest (1,012 sentences) is the sentence-level test, but its Papiamento references use Curaçao spelling: the
fine-tuned model writes Aruban spelling (*cu*, *y*, *investigacion*), which lowers its eng→pap score there.
`checkpoints/mvp_translator` is NLLB-200-distilled-600M fine-tuned on 200k filtered mined pairs (stage 1,
checkpoint at step 6,000), then on clean corpora plus the own pairs (stage 2). All runs are in
`checkpoints/eval_all.log`.

Effect of the Aruban spelling converter on eng→pap output (`checkpoints/mvp_translator`, own Aruban test set,
measured by pap-trainer, details in `checkpoints/aruban_rate.txt`): BLEU 25.7 → 33.8, chrF++ 46.2 → 49.0, share of
output tokens in the AB 2018 lexicon 81.5 % → 85.2 %.

### Topic categorization (`nmt/train_classifier.py`)

Model `checkpoints/mvp_topic` = **`cis-lmu/glot500-base`** (word embeddings frozen), fine-tuned 3 epochs on a
**13,500-post snapshot** of a local news site (2023-01 to 2025-03). A retrain on all 31,934 posts (11 labels incl. Economia; `checkpoints/mvp_topic_full`) scored macro-F1 0.754 vs 0.757 for this model on the same 3,094-post shared test (2026-08-26..11-29), so this model was kept.
Input: title + first 400 tokens. Split by date: train 11,385 posts up to 2024-12-31, dev 670,
**test 1,340 (2025-01-27 to 2025-03-18)**. Glot500 and XLM-R tied on dev macro-F1 (0.8204 vs 0.8202); Glot500 was kept.

Label set (10): Politica, Suceso, Deporte, Internacional (+ Region), Arte & Entretenimento (+ Carnaval),
Den Perspectiva (opinion), Corte, Obituario, Loteria, and **Local** (the site's catch-all, used only when no topical
category applies; capped at 4,000 in train). Featured, Video and Uncategorized are ignored; Economia (16 posts in
the snapshot) was dropped as too rare. A post with several topical categories gets the rarest one.

| News test (n=1,340) | `glot500-base` (chosen) | `xlm-roberta-base` |
|---|---|---|
| Accuracy (majority class "Local": 0.595) | **0.778** | 0.765 |
| Macro-F1, 10 labels | **0.750** | 0.724 |
| Macro-F1 without Obituario and Loteria (near-template text, F1 ≈ 0.95–1.0) | **0.694** | 0.663 |

Most errors involve the catch-all: 107 "Local" posts predicted Politica, 34 Suceso, 33 Arte & Entretenimento;
Internacional has low recall (0.29, often predicted Local). Many "Local" posts are topically political, so part of
this is label noise in the source categories. Per-class report and confusion matrix: `checkpoints/mvp_topic/metrics.json`.

| SIB-200 Papiamento (`pap_Latn`, Curaçao spelling) | `glot500-base` | `xlm-roberta-base` |
|---|---|---|
| News model, zero-shot on the 3 shared labels (politics, sports, entertainment; n=74, chance 0.33), accuracy | 0.892 | 0.770 |
| Fine-tuned on SIB-200 train, 7 labels (n=204, `nmt/train_sib200.py`), accuracy / macro-F1 | **0.833 / 0.819** | 0.814 / 0.809 |

### Search embedding model (`nmt/embed_benchmark.py`)

Cross-lingual retrieval on FLORES-200 devtest (1,012 sentence pairs): each sentence is a query against all
1,012 sentences in the other language; top-1 = its own translation is the nearest neighbour. CPU, fp32.
FLORES Papiamento is Curaçao spelling, and bitext matching is easier than question → passage search, so this
ranks the models for cross-lingual alignment; it is not a search-quality score.

| Model | pap→eng top-1 | eng→pap top-1 | Params (M) | Dim | Sentences/s (CPU) |
|---|---|---|---|---|---|
| `intfloat/multilingual-e5-base` (chosen) | **0.997** | **0.994** | 278 | 768 | 40 |
| `sentence-transformers/LaBSE` | 0.992 | 0.977 | 472 | 768 | 44 |
| `BAAI/bge-m3` | 0.980 | 0.967 | 568 | 1024 | 11 |

Index (docs v3, 2026-11-30): **159,876 passages from 38,243 documents**: news 94,262 (all 31.9k news
posts plus archive.org newspapers), government 30,912 (all Papiamento gobierno.aw pages plus archive.org government
records), culture 19,095, education 11,823 (now including Papiamento Wikipedia and StoryWeaver books), religion 2,574,
other 1,210. The last incremental rebuild reused 152,524 embeddings and embedded 7,352 new passages on the CPU.

Ranking: BM25 and dense rankings are fused with RRF, then multiplied by tunable priors in `nmt/search_index.py`:
gobierno.aw pages ×2.0 (current official information), archive.org OCR scans ×0.75, gobierno.aw "Home" hub page ×0.5,
and dated documents up to ×1.10 for recency (half-life 5 years). The app shows archive.org results separately under
"From the archives" (`PapiamentoToolkit.search_grouped`). "Government services (gobierno.aw)" restricts results to
current government pages.

### Sentiment (smoke test, not a benchmark)

30 short hand-made Aruban sentences (10 positive, 10 neutral, 10 negative) in `data/splits/sentiment_smoke.tsv`.
They are deliberately clear-cut, so this only shows that the translate-then-classify chain works end to end.

| Translator | Accuracy |
|---|---|
| `facebook/nllb-200-distilled-600M` (fallback) | 30/30 (100 %) |
| `checkpoints/mvp_translator` | 30/30 (100 %) |

The base model mistranslated day names (`diahuebs` → "Monday") and idioms (`laga nos warda` → "allowed us to
stay", `e lus a bay` → "the light came on") without changing the sentiment; `mvp_translator` gets all of these right
("on Thursday", "left us waiting", "the light went out").

## Legacy (2022)

The first version of this repo (2022) was a Keras LSTM encoder–decoder trained from scratch, following
[this tutorial](https://machinelearningmastery.com/develop-neural-machine-translation-system-keras/).
Everything from that version now lives in [`legacy/`](legacy/) and is kept for reference only. See
[`legacy/README.md`](legacy/README.md).
