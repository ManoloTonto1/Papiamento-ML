# Architecture

This page describes how Papiamento-ML is built: the data pipeline, each model, and how they fit together.
Diagrams use Mermaid, which GitHub renders.

## System overview

```mermaid
flowchart LR
    subgraph Sources
        A1[archive.org<br/>Biblioteca Nacional Aruba]
        A2[Local news site<br/>WordPress API]
        A3[gobierno.aw<br/>pap / nl / en pages]
        A4[OPUS: NLLB mined,<br/>Tatoeba, wikimedia, ...]
        A5[ARUBAGOV33<br/>AB 2018 word list]
        A6[Own pairs,<br/>Claude-written pairs,<br/>Lago 1953]
    end
    subgraph Data["Data pipeline (nmt/)"]
        B1[clean_mono.py<br/>split, quality, GlotLID,<br/>orthography, dedup]
        B2[align_gobierno.py<br/>Gale-Church + encoder filter]
        B3[score_pairs.py<br/>dual cross-entropy filter]
        B4[spelling converter<br/>Curaçao → Aruban]
    end
    subgraph Models
        C1[Translators<br/>NLLB-200 600M]
        C2[Topic classifier<br/>Glot500-base]
        C3[Search index<br/>e5-base + BM25]
        C4[Sentiment<br/>translate → RoBERTa]
    end
    A1 & A2 & A3 --> B1
    A3 --> B2
    A4 --> B3
    A5 --> B4
    B1 --> C2 & C3
    B1 -->|back-translation| C1
    B2 & B3 & A6 --> C1
    B4 --> C1
    C1 & C2 & C3 & C4 --> D[PapiamentoToolkit<br/>nmt/pipeline.py]
    D --> E1[Gradio demo app]
    D --> E2[translate_cli.py]
    C1 & C2 --> E3[Hugging Face<br/>weights + cards]
```

Scraped text never leaves the machine. Only code, model weights, model cards and the rebuild-from-source recipe are
published (see [`hf/LICENSES.md`](../hf/LICENSES.md)).

## Translators: NLLB-200 distilled 600M

| | |
|---|---|
| Architecture | Transformer encoder–decoder (`M2M100ForConditionalGeneration`) |
| Size | ~615M parameters; 12 encoder + 12 decoder layers, d_model 1024, 16 heads, FFN 4096 |
| Vocabulary | SentencePiece, 256,206 tokens shared by 200 languages; language tags `eng_Latn`, `pap_Latn`, `nld_Latn` |
| Context | 1,024 positions (training truncates at 128 tokens by default, `--max_len`) |
| Base license | CC-BY-NC-4.0, so the fine-tunes are non-commercial |

**How a translation runs:** the source sentence is tokenised with the source language tag, the encoder builds a
representation, and the decoder generates the target, forced to start with the target language tag
(`forced_bos_token_id`). For eng→pap the output then passes through the Aruban spelling converter.

### Fine-tuning recipe

```mermaid
flowchart TB
    N[facebook/nllb-200-distilled-600M] --> S1
    S1["Stage 1: 200k mined pairs<br/>(best of 1M by dual cross-entropy)"] -->|checkpoint 6000| S2
    S2["Stage 2: clean corpora + own pairs ×10"] --> MVP[mvp_translator / release_pap2en<br/>pap→eng]
    S2 --> R2["Round 2b: Aruban-spelling targets,<br/>calendar and number pairs,<br/>weekday-filtered mined sample"]
    R2 --> EN[round2b / release_en2pap<br/>eng→pap]
    EN --> R3["Round 3 (in progress): back-translated news,<br/>Claude pairs, Lago 1953, weekday templates"]
```

- Every pair is used in both directions.
- Settings: bf16, Adafactor, gradient checkpointing, frozen embeddings (`--freeze_embed`), chunked loss over the
  256k vocabulary, so it fits an 8 GB GPU.
- **Pair filtering:** each mined pair is scored with the model's cross-entropy in both directions. Pairs where both are
  low and close together are kept (Junczys-Dowmunt 2018).
- **Aruban spelling:** training targets are passed through the converter (`*_aw.tsv` copies), so the model learns to
  write Aruban spelling itself.
- **Back-translation:** real Aruban sentences are translated pap→eng, then used as (synthetic English → real Aruban)
  pairs for eng→pap.

## Spelling converter (`nmt/education.py`)

A rule system, not a neural model. For each word, in order:

1. **Native rulings** (`data/rulings/native_rulings.tsv`): context regexes from a native speaker, e.g. `sera conoci` stays.
2. **Protected:** words already in the AB 2018 lexicon, acronyms and abbreviations are never changed.
3. **Variant list:** Curaçao forms mapped to their Aruban form (`wesu → weso`, `djaluna → dialuna`).
4. **Spelling rules:** `k → c`, `-shon → -cion`, `s → c`, ... The result is accepted only if it is in the lexicon.

Capitalisation is preserved. Unit tests: `tests/test_education.py`.

## Topic classifier: Glot500-base

| | |
|---|---|
| Architecture | XLM-RoBERTa encoder (`XLMRobertaForSequenceClassification`) |
| Size | ~395M parameters; 12 layers, hidden 768, 12 heads, FFN 3072 |
| Vocabulary | 401,145 tokens (extended for 500+ languages, including Papiamento) |
| Head | Linear classifier on the `<s>` token; 10 labels |
| Input | Title + first 400 tokens of the article (max 512) |
| Training | 3 epochs, lr 3e-5, frozen word embeddings, split by date |

Glot500 was chosen over XLM-R base by a head-to-head test (accuracy 0.778 vs 0.765, macro-F1 0.750 vs 0.724 on the same news test).
A second head trained on SIB-200 (7 standard topics) is the openly licensed alternative.

## Search: hybrid retrieval

```mermaid
flowchart LR
    Q[Query, eng or pap] --> T{English?}
    T -->|yes| TR[translate eng→pap<br/>for keyword side]
    T -->|no| BM
    TR --> BM[BM25 over passages]
    Q --> EMB[multilingual-e5-base<br/>query embedding]
    EMB --> DN[cosine top 200]
    BM --> F[Reciprocal rank fusion, k=60]
    DN --> F
    F --> P["Priors: gobierno.aw ×2.0,<br/>archive OCR ×0.75, recency ≤ ×1.1"]
    P --> R[Main results + separate archive section]
```

- **Embedding model:** `intfloat/multilingual-e5-base` (XLM-R architecture, 12 layers, hidden 768, ~278M parameters),
  chosen by FLORES pap↔eng retrieval accuracy (99.7%).
- **Passages:** documents are packed into ~250-word passages. The index is incremental: unchanged passages keep their
  embeddings.
- **Size (2026-11-30):** 152,568 passages from 33,447 documents (news, government, culture, education, religion).

## Sentiment

A stopgap pipeline: translate pap→eng with the translator, then classify with
`cardiffnlp/twitter-roberta-base-sentiment-latest` (positive / neutral / negative). A native Papiamento model needs
labelled data (issue #22).

## Planned: Aruban Papiamento LLM

See [`docs/llm-plan.md`](llm-plan.md) and milestones M5–M6.

```mermaid
flowchart LR
    B[Apache-2.0 base<br/>Qwen3.5 4B/9B or Gemma 4 12B] --> CP[Continued pretraining<br/>LoRA on Aruban text]
    CP --> SFT[Instruction tuning<br/>translation, spelling, grammar,<br/>RAG answers with citations]
    SFT --> PT[Preference tuning<br/>from user feedback]
    PT --> EV{Aruban eval suite +<br/>memorisation test +<br/>native review}
    EV --> REL[Release weights]
```
