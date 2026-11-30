# Papiamento-ML

Open language tools for **Papiamento**, with a focus on the **Aruban** variety and spelling
(`cu`, `con`, `-cion`, `y`), as opposed to the Curaçao/Bonaire spelling (`ku`, `kon`, `-shon`, `i`)
that dominates most public corpora.

It is meant for education and for searching Aruban cultural and government information.
The MVP has these capabilities behind one Python class and one local demo app:

| Capability | How it works (MVP) | Model |
|---|---|---|
| **Translation** eng ↔ pap | NLLB-200 fine-tuned on Papiamento pairs, both directions in one model | `checkpoints/mvp_translator` (falls back to `facebook/nllb-200-distilled-600M`) |
| **Topic categorization** | XLM-R / Glot500 encoder fine-tuned on 24ora.com news categories | `checkpoints/mvp_topic` |
| **Sentiment** | Translate pap → eng, then an off-the-shelf English sentiment model (positive / neutral / negative). No Papiamento sentiment data exists yet. | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| **Search** (English or Papiamento queries) | Hybrid BM25 + dense retrieval over government, culture and news passages, fused with reciprocal rank fusion; English queries are also translated for the keyword side; results can be translated to English | `intfloat/multilingual-e5-base` (chosen by benchmark, below) |
| **Spelling** | Curaçao/Bonaire → Aruban spelling. Words already in the AB 2018 lexicon are never changed; other words are converted (variant list, then spelling rules) only into a form that is in the lexicon. On by default for every eng→pap translation (`aruban_spelling=True`); the raw model output stays available | ARUBAGOV33 word lists |
| **Words** | English ↔ Aruban Papiamento word lookup | ARUBAGOV33 lexicon |

Roadmap: https://claude.ai/artifact/W4Sz3BvHxpSvpjyZRaRwK8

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

Settings (environment variables):

| Variable | Default |
|---|---|
| `TRANSLATOR_PATH` | `checkpoints/mvp_translator` if present, else `facebook/nllb-200-distilled-600M` |
| `TOPIC_PATH` | `checkpoints/mvp_topic` |
| `SENTIMENT_MODEL` | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| `SEARCH_INDEX` | `data/index` |
| `PAP_DEVICE` | automatic (`cuda` when free, else `cpu`) |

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
| 1 | `../papiamento-web-scraper/*.py` | Scrape 24ora.com news, gobierno.aw pages and archive.org text into `data/raw/` |
| 2 | `nmt/prepare_own_data.py` | Hand-made eng–pap pairs → `data/splits/{train,dev,test}.tsv` |
| 3 | `nmt/align_gobierno.py` | Align gobierno.aw Papiamento pages with their English/Dutch twins → parallel pairs |
| 4 | `nmt/build_aruba_lexicon.py` | eng–pap word pairs from the ARUBAGOV33 open dataset |
| 5 | `nmt/clean_mono.py` | Clean monolingual text, split into Aruban / Curaçao spelling → `data/mono/` |
| 6 | `nmt/build_dataset.py` | Build `stage1_raw.tsv` (mined OPUS NLLB pairs) and `stage2.tsv` (clean corpora + own data); held-out sets are removed |
| 7 | `nmt/score_pairs.py` | Dual conditional cross-entropy filtering of the mined pairs → `stage1.tsv` |
| 8 | `nmt/train.py` | Fine-tune NLLB-200: stage 1 on filtered mined data, stage 2 on clean data |
| 9 | `nmt/evaluate.py` | BLEU / chrF++ in both directions on a held-out test file |
| 10 | `nmt/select_aruba_candidates.py` | Pick everyday Aruban sentences for a human-verified test set |
| 11 | `nmt/train_classifier.py` | Topic classifier on 24ora.com categories → `checkpoints/mvp_topic` |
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
| 24ora.com news | Topic classifier, monolingual text, app examples | Copyrighted news. **Local only** |
| archive.org scans (newspapers, magazines) | Monolingual text | Mixed rights. **Local only** |

**Never commit scraped news or newspaper text.** `data/raw/`, `data/processed/`, `data/mono/`,
`data/index/`, `checkpoints/` and `models/` are in `.gitignore`; keep it that way. Only code, small hand-made files
(such as `data/splits/sentiment_smoke.tsv`) and results summaries belong in git.

## Results

Numbers below are on held-out data the models never saw in training.

### Translation (`nmt/evaluate.py`)

| Model | Test set | pap→eng BLEU / chrF++ | eng→pap BLEU / chrF++ |
|---|---|---|---|
| `facebook/nllb-200-distilled-600M` (base) | own test (`data/splits/test.tsv`) | _TBD_ | _TBD_ |
| `checkpoints/mvp_translator` | own test | _TBD_ | _TBD_ |
| `checkpoints/mvp_translator` | FLORES-200 devtest | _TBD_ | _TBD_ |

Effect of the Aruban spelling converter on eng→pap output (`checkpoints/mvp_translator`, own Aruban test set,
measured by pap-trainer, details in `checkpoints/aruban_rate.txt`): BLEU 25.7 → 33.8, chrF++ 46.2 → 49.0, share of
output tokens in the AB 2018 lexicon 81.5 % → 85.2 %.

### Topic categorization (`nmt/train_classifier.py`)

TOPIC_RESULTS_PLACEHOLDER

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

Index size: SEARCH_INDEX_PLACEHOLDER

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

The first version of this repo (2022) was a Keras LSTM encoder–decoder following
[this tutorial](https://machinelearningmastery.com/develop-neural-machine-translation-system-keras/).
Its files are kept for reference but are not part of the MVP:

- `src/1_dataCleaner.py`, `src/2_datasetreduction.py`, `src/3_neuraltranslationmodel.py`, `src/4_evaluate.py`,
  `src/user_input_test.py`, `src/datashaver.py`, `src/pdf-to-txt.py`
- `model.h5`, `model.png`, `english-papiamento*.pkl`
- word lists and raw text: `papiamento_dictionar.txt`, `papiamento_words.txt`, `vocabulario.txt`, `data.txt`, `sample.txt`, `batch1.txt`, `test.txt`
- `src/upload/` and `package.json`: a small Node.js Firebase uploader
