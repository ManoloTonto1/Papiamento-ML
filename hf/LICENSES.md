# Licence audit for the Hugging Face release

Checked 2026-11-30 against the live pages: the Hugging Face API license tags and model/dataset cards, the
OPUS corpus pages, the LICENSE files shipped with the OPUS downloads in `data/raw/opus/*/LICENSE`, and the
site copyright pages. This is not legal advice. Have someone qualified confirm the verdicts marked "blocked"
or "ask".

## Release policy (2026-11-30)

Decided by the project owner on 2026-11-30:

1. **We release model weights, model cards and the rebuild-from-source recipe.** Some weights were trained on
   copyrighted text (a local Aruban news site, NLLB web-crawl sentences from gobierno.aw).
2. **We never release third-party text in any format.** That includes TSV, JSONL, Parquet, pickles, search indexes,
   embeddings with attached text, and training mixes. `hf/upload.py` enforces this with an allow-list per target and
   a deny-list of source names.
3. **Why releasing the weights is acceptable here:** the classifiers output only a label and a score, and the
   translators only translate the text they are given. Neither can reproduce the articles or pages they were trained on.
4. **The future LLM is different.** A generative model can memorise and regurgitate training text, so it must pass
   a memorisation test (verbatim and near-verbatim continuation of held-out training passages) before any release.
   See issue #24.
5. **Removal requests:** rights holders can ask for a model to be removed, or retrained without their material,
   by opening a GitHub issue at https://github.com/ManoloTonto1/Papiamento-ML/issues. Every model card says so.

The verdicts below were written before this policy. Where they say "blocked" for weights trained on copyrighted
text, the policy now applies. The "never redistribute the text" verdicts still stand.

## Base models

| artifact | licence | source | consequence |
|---|---|---|---|
| facebook/nllb-200-distilled-600M | CC-BY-NC-4.0; the card adds "NLLB-200 is a research model and is not released for production deployment" | https://huggingface.co/facebook/nllb-200-distilled-600M | Both translators must be released non-commercial (cc-by-nc-4.0) with attribution, and the cards repeat the research-model caveat. **Also relevant to the app itself:** a public or commercial deployment of the translator goes against this caveat and the NC licence. |
| cis-lmu/glot500-base | Apache-2.0 | https://huggingface.co/cis-lmu/glot500-base | No restriction from the base model on the topic classifier |
| FacebookAI/xlm-roberta-base (benchmark only, not released) | MIT | https://huggingface.co/FacebookAI/xlm-roberta-base | none |

## Training and evaluation data

| corpus | used in | licence (verbatim) | source | verdict |
|---|---|---|---|---|
| NLLB mined bitext (OPUS NLLB v1) | stage 1, round2b (20k sample) | "License: ODC-By"; AllenAI card: "released under the terms of ODC-BY … you are also bound to the respective Terms of Use and License of the original source" | https://opus.nlpl.eu/NLLB/corpus/version/NLLB , https://huggingface.co/datasets/allenai/nllb | OK to train on and release a model trained on it (Meta trained NLLB on the same data); **do not redistribute the text** |
| Tatoeba (OPUS) | stage 2 | "License: CC BY 2.0 FR" | https://opus.nlpl.eu/Tatoeba/corpus/version/Tatoeba | OK, attribution |
| translatewiki (OPUS) | stage 2 | "License: CC BY 3.0" | https://opus.nlpl.eu/translatewiki/corpus/version/translatewiki | OK, attribution |
| wikimedia (OPUS) | stage 2 | "License: CC-BY-SA 4.0" | https://opus.nlpl.eu/wikimedia/corpus/version/wikimedia | OK for training; don't redistribute the text (share-alike would apply) |
| **QED (OPUS)** | stage 2: 22 of 6,821 rows; therefore in BOTH translators | "The QED Corpus is made public for RESEARCH purpose only … Copyright Qatar Computing Research Institute. All rights reserved." | https://opus.nlpl.eu/QED/corpus/version/QED , `data/raw/opus/QED/LICENSE` | **BLOCKER** for public weights: a public CC-BY-NC model is wider than "research only". Retrain without it. |
| **gobierno.aw pap–en pairs** | round2b (554 pairs, x2) | "no ta exisiti libertad di copiamento, cu excepcion di textonan di lei; tur derecho di autor … ta keda reserva" and the user "no mag di … copia, cambia of plama e informacion aki" | https://www.gobierno.aw/copyright | **BLOCKER** for the en2pap weights and never redistribute. Retrain without it, or ask BUVO (buvo@aruba.gov.aw) for permission. Law texts are exempt. |
| **local news site** | topic classifier (13,500 posts) | footer: "© the publisher" (no reuse licence found) | (withheld until asked) | Weights may be released under the release policy (2026-11-30); **never redistribute the text**. Permission request still open (#31). |
| Papiamento Open Data (ARUBAGOV33) | AB 2018 lexicon, calendar/numbers, spelling converter | "The data is licensed under CC BY 4.0" (prompts: CC0) | https://github.com/ARUBAGOV33/papiamento , `data/raw/arubagov33/README.md` | OK, attribution: "Papiamento Open Data contributors, https://github.com/ARUBAGOV33/papiamento, CC BY 4.0" |
| AB 2018 no. 68 (law) | basis of the above | law text, which gobierno.aw explicitly exempts from copyright | https://archive.org/details/DWJZ-AB2018No.68 | OK |
| FLORES-200 / FLORES+ | evaluation only | CC-BY-SA-4.0 (HF license tag on both openlanguagedata/flores_plus and facebook/flores; the GitHub README returned 503) | https://huggingface.co/datasets/openlanguagedata/flores_plus , https://huggingface.co/datasets/facebook/flores | OK to report scores; don't re-upload (point to upstream) |
| Tatoeba nl–pap (OPUS v2026-07-08, `data/raw/opus_nl/Tatoeba`) | `nld_pap_v2.tsv` (38 of 54 pairs kept) | "License: CC BY 2.0 FR" | https://opus.nlpl.eu/Tatoeba/corpus/version/Tatoeba | OK, attribution |
| translatewiki nl–pap (OPUS v2025-01-01, `data/raw/opus_nl/translatewiki`) | `nld_pap_v2.tsv` (511 of 1,210) | "License: CC BY 3.0" | https://opus.nlpl.eu/translatewiki/corpus/version/translatewiki | OK, attribution |
| wikimedia nl–pap (OPUS v20260327, `data/raw/opus_nl/wikimedia`) | `nld_pap_v2.tsv` (313 of 422) | "License: CC-BY-SA 4.0" | https://opus.nlpl.eu/wikimedia/corpus/version/wikimedia | OK for training; don't redistribute the text (share-alike would apply) |
| Ubuntu nl–pap (OPUS v14.10, `data/raw/opus_nl/Ubuntu`) | `nld_pap_v2.tsv` (47 of 200 UI strings) | LICENSE file: "The data set comes with the same license as the original sources"; source is Launchpad translations, which Launchpad licenses under BSD | https://opus.nlpl.eu/Ubuntu/corpus/version/Ubuntu , https://translations.launchpad.net | OK for training (BSD, attribution); don't redistribute the text as our own release. Licence not stated per string: drop it if in doubt (47 rows) |
| gobierno.aw nl–pap pairs (`gobierno_pap_nl.tsv`) | `nld_pap_v2.tsv` (3,755 of 3,929, source=gobierno) | see the gobierno.aw pap–en row: all rights reserved | https://www.gobierno.aw/copyright | Weights only, under the release policy; **never redistribute the text**. Same BUVO caveat as the pap–en pairs |
| **QED nl–pap (OPUS)** | not used (26 pairs exist) | research only (see QED above) | https://opus.nlpl.eu/QED/corpus/version/QED | **never use**; not downloaded |
| FLORES-200 nld_Latn (dev, devtest; from the local `flores200_dataset.tar.gz`) | evaluation only: `data/splits/flores_{dev,devtest}_nld_pap.tsv` | CC-BY-SA-4.0 (as FLORES above) | https://huggingface.co/datasets/openlanguagedata/flores_plus | OK to report scores; don't re-upload |
| SIB-200 | evaluation, and the SIB-200 classifier | metadata `license: cc-by-sa-4.0`; the card prose says "The licensing status of the data is CC 4.0 Commercial"; no LICENSE file in the repo | https://huggingface.co/datasets/Davlan/sib200 | Treat as CC-BY-SA-4.0: the sentences are FLORES-200 sentences (CC-BY-SA-4.0) and that is the stricter reading. A classifier trained only on it can be released as CC-BY-SA-4.0. |
| A small set of the author's early hand-made pairs (`legacy/data.txt`, `legacy/test.txt`, and the `legacy/english-papiamento*.pkl` pickles made from them) | stage 2 and eval | the author's own work | (n/a) | **not released** (the author judged their quality too low, 2026-11-30); `hf/upload.py` denies `legacy/` as a whole, plus `own_pairs`, `legacy/data.txt`, `legacy/test.txt` and any `.pkl` |
| Native-speaker spelling rulings (`native_rulings.tsv`) | spelling converter | the author's own work | (n/a) | OK, CC BY 4.0 (proposed) |
| Claude-written everyday sentence pairs (`data/claude_pairs`, Track A, 806 rows) | `everyday_sentences` dataset config | written by Claude (Anthropic); 45 English sentences from Tatoeba (CC BY 2.0 FR) | (n/a) | OK, CC BY 4.0 (proposed) with Tatoeba attribution; card states they are machine-written and not yet reviewed by a native speaker |
| Archive/newspaper OCR (archive_aruba, archive_more, aruba_sent_candidates), search index | app only | various, mostly in copyright | (n/a) | never publish |
| Dictionary scans (`data/raw/dictionaries`) and `legacy/batch1.txt`, `legacy/sample.txt`, `legacy/papiamento_dictionar.txt`, `legacy/papiamento_words.txt`, `legacy/vocabulario.txt` | not used for training | unknown or in copyright | (n/a) | never publish |

Dutch–Papiamento (issue #11, checked 2026-12-01 with the OPUS API for `nl`/`nld` × `pap`): OPUS has direct nl–pap
bitext only for Tatoeba, translatewiki, wikimedia, Ubuntu and QED. NLLB, CCMatrix, CCAligned/MultiCCAligned, XLEnt,
WikiMatrix, bible-uedin, GNOME and KDE4 have no nl–pap pair (Papiamento appears there only paired with English, if at all).
Build and counts: `nmt/build_nld_pap.py`, `data/processed/nld_pap_v2.stats.json`.

## Verdict per release artifact

All repos live under the Hugging Face org **grapeseed-tech** and are credited to Grapeseed (https://www.grapeseed.nl).
Owner decision (2026-11-30): free for education, research and personal use under CC BY-NC 4.0; commercial use needs a
separate license from Grapeseed (https://www.grapeseed.nl/contact). Exceptions forced by upstream terms: the SIB-200
classifier stays CC BY-SA 4.0, and the ARUBAGOV33-derived tables stay CC BY 4.0.

| artifact | proposed repo | licence | status |
|---|---|---|---|
| en2pap translator (v1: `checkpoints/round3_en2pap/checkpoint-4961`; v0: `checkpoints/release_en2pap/final_epoch1`) | `grapeseed-tech/nllb-600m-papiamento-aruba-en2pap` | cc-by-nc-4.0 | **ready** (web-crawl overlap accepted 2026-11-30): retrained without QED and without the gobierno.aw pairs we collected (verified 0 rows; 19 more NLLB-crawl rows matching known gobierno.aw sentences were also removed from its mix). Residual: stage 1 (shared by both models) holds ~190 NLLB-crawl rows matching gobierno.aw sentences. |
| pap2en translator (v1: `checkpoints/round3_pap2en/final`; v0: `checkpoints/release_pap2en/final`) | `grapeseed-tech/nllb-600m-papiamento-aruba-pap2en` | cc-by-nc-4.0 | **ready** (web-crawl overlap accepted 2026-11-30): stage 2 retrained without QED (verified 0 rows). Same stage-1 residual as above. |
| SIB-200 topic classifier (`checkpoints/sib200_glot500-base`) | `grapeseed-tech/glot500-papiamento-sib200-topic` | cc-by-sa-4.0 | **ready** (SIB-200 CC-BY-SA-4.0 + glot500-base Apache-2.0) |
| topic classifier (`checkpoints/mvp_topic`) | `grapeseed-tech/glot500-papiamento-news-topic` | cc-by-nc-4.0 (owner decision 2026-11-30) | **ready** under the release policy: weights only, the news text is never released. The SIB-200 classifier (CC-BY-SA-4.0) stays available as the openly licensed alternative. |
| dataset (`hf/dataset/`) | `grapeseed-tech/papiamento-aruba-pairs` (dataset) | cc-by-nc-4.0; ARUBAGOV33-derived tables stay cc-by-4.0 | **ready**: Claude-written everyday sentences (unreviewed, flagged), ARUBAGOV33-derived tables, native rulings. No own pairs. |

Also note: the models were fine-tuned on CC-BY-SA text (wikimedia). The common reading is that model weights are
not an adaptation of the training text, so share-alike does not carry over. We still attribute it in the cards.

**v1 (2026-12-01):** both translators were retrained (round 3) under the weights-only release policy: they add
622 aligned gobierno.aw pairs and (en2pap only) 90k back-translated pairs whose Papiamento side is news, newspaper
archive and government text. Still no QED rows and no 2022 own pairs. No training text is uploaded.

## Stage-1 web-crawl overlap (owner decision)

The NLLB mined corpus is a web crawl, and it contains sentences from gobierno.aw. Of the 200k scored stage-1
pairs, 191 match a gobierno.aw sentence we know of (386 of the raw top 1M). Stage-1 checkpoint-6000 saw roughly
half of them, and both release models build on that checkpoint. This is the same crawl Meta used to train the
NLLB-200 base model, which is published under CC-BY-NC-4.0. The OPUS/AllenAI terms (ODC-By, "bound to the
respective Terms of Use … of the original source") cover it in the same way as for any model trained on NLLB data.

Options:
(a) accept it, as every NLLB-200 fine-tune does, and set the translator targets in `upload.py` to "ready"; or
(b) retrain stage 1 without the matching rows (~1.5 h GPU) and redo stage 2 and the Aruban round (~30 min).
    Only sentences we have seen on gobierno.aw can be matched, so (b) reduces the overlap but cannot prove it is gone.
