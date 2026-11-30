# Licence audit for the Hugging Face release

Checked 2026-11-30 against the live pages: the Hugging Face API license tags and model/dataset cards, the
OPUS corpus pages, the LICENSE files shipped with the OPUS downloads in `data/raw/opus/*/LICENSE`, and the
site copyright pages. This is not legal advice. Have someone qualified confirm the verdicts marked "blocked"
or "ask".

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
| **local news site** | topic classifier (13,500 posts) | footer: "© the publisher" (no reuse licence found) | (withheld until asked) | **BLOCKER** for the topic model; never redistribute the text. Needs written permission from the publisher. |
| Papiamento Open Data (ARUBAGOV33) | AB 2018 lexicon, calendar/numbers, spelling converter | "The data is licensed under CC BY 4.0" (prompts: CC0) | https://github.com/ARUBAGOV33/papiamento , `data/raw/arubagov33/README.md` | OK, attribution: "Papiamento Open Data contributors, https://github.com/ARUBAGOV33/papiamento, CC BY 4.0" |
| AB 2018 no. 68 (law) | basis of the above | law text, which gobierno.aw explicitly exempts from copyright | https://archive.org/details/DWJZ-AB2018No.68 | OK |
| FLORES-200 / FLORES+ | evaluation only | CC-BY-SA-4.0 (HF license tag on both openlanguagedata/flores_plus and facebook/flores; the GitHub README returned 503) | https://huggingface.co/datasets/openlanguagedata/flores_plus , https://huggingface.co/datasets/facebook/flores | OK to report scores; don't re-upload (point to upstream) |
| SIB-200 | evaluation, and the SIB-200 classifier | metadata `license: cc-by-sa-4.0`; the card prose says "The licensing status of the data is CC 4.0 Commercial"; no LICENSE file in the repo | https://huggingface.co/datasets/Davlan/sib200 | Treat as CC-BY-SA-4.0: the sentences are FLORES-200 sentences (CC-BY-SA-4.0) and that is the stricter reading. A classifier trained only on it can be released as CC-BY-SA-4.0. |
| Author's own pairs (data.txt / test.txt) and native_rulings.tsv | stage 2 and eval | the author's own work | (n/a) | **ASK**: the author must confirm the pairs are their own, not copied from a dictionary, and choose a licence (CC BY 4.0 proposed) |
| Archive/newspaper OCR (archive_aruba, archive_more, aruba_sent_candidates), search index | app only | various, mostly in copyright | (n/a) | never publish |
| Dictionary scans (`data/raw/dictionaries`) and `batch1.txt`, `sample.txt`, `papiamento_dictionar.txt`, `vocabulario.txt` | not used for training | unknown or in copyright | (n/a) | never publish |

## Verdict per release artifact

| artifact | proposed repo | licence | status |
|---|---|---|---|
| en2pap translator (`checkpoints/round2b/final`) | `<hf-user>/nllb-600m-papiamento-aruba-en2pap` | cc-by-nc-4.0 | **blocked**: QED + gobierno.aw in training. Fix: retrain stage 2 and round 2b without both (~35 min GPU). |
| pap2en translator (`checkpoints/mvp_translator`) | `<hf-user>/nllb-600m-papiamento-aruba-pap2en` | cc-by-nc-4.0 | **blocked**: 22 QED rows in stage 2. Fix: retrain stage 2 without QED (~13 min GPU). |
| topic classifier (`checkpoints/mvp_topic`) | `<hf-user>/glot500-papiamento-news-topic` | n/a until cleared | **blocked**: news site © the publisher. Alternative: the SIB-200 classifier (CC-BY-SA-4.0). |
| dataset (`hf/dataset/`) | `<hf-user>/papiamento-aruba-pairs` (dataset) | cc-by-4.0 | **ready** once the author confirms ownership and licence of the own pairs |

Also note: the models were fine-tuned on CC-BY-SA text (wikimedia). The common reading is that model weights are
not an adaptation of the training text, so share-alike does not carry over. We still attribute it in the cards.
