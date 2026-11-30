---
# CC BY-NC 4.0 for our own content (owner decision 2026-11-30). The ARUBAGOV33-derived tables keep CC BY 4.0.
license: cc-by-nc-4.0
language:
- pap
- en
task_categories:
- translation
pretty_name: Papiamento (Aruba) everyday sentences, AB 2018 lexicon and calendar/number phrases
size_categories:
- 1K<n<10K
tags:
- papiamento
- papiamento-aruba
- aruba
- low-resource
configs:
- config_name: everyday_sentences
  default: true
  data_files:
  - split: train
    path: data/everyday_sentences_train.tsv
  - split: validation
    path: data/everyday_sentences_validation.tsv
  - split: test
    path: data/everyday_sentences_test.tsv
- config_name: aruba_lexicon
  data_files: data/aruba_lexicon.tsv
- config_name: calendar_numbers
  data_files: data/calendar_numbers.tsv
- config_name: calnum_check
  data_files: data/calnum_check.tsv
---

# Papiamento (Aruba) everyday sentences, AB 2018 lexicon and calendar/number phrases

> **Made by [Grapeseed](https://www.grapeseed.nl).** Free for education, research and personal use under
> [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): credit Grapeseed and link back here.
> **Commercial use needs a separate license from Grapeseed**: ask via https://www.grapeseed.nl/contact.

Small English–Papiamento resources in **Aruban spelling** (Landsverordening schrijfwijze Papiamento,
AB 2018 no. 68). The lexicon and calendar/number tables were used to fine-tune and evaluate the
[en2pap](https://huggingface.co/grapeseed-tech/nllb-600m-papiamento-aruba-en2pap) and
[pap2en](https://huggingface.co/grapeseed-tech/nllb-600m-papiamento-aruba-pap2en) translators. The everyday sentences
are new and were not used to train the released translators.

## Files

All files are tab-separated, UTF-8, with a header row.

| config / file | rows | columns | what it is | license |
|---|---|---|---|---|
| `everyday_sentences` (train / validation / test) | 644 / 81 / 81 | id, eng, pap, confidence, source, notes | Everyday English sentences with Aruban Papiamento translations **written by Claude (Anthropic)** using the AB 2018 word list. **Not yet reviewed by a native speaker.** See below. | CC BY-NC 4.0 (Grapeseed); 45 English sentences from Tatoeba, CC BY 2.0 FR |
| `aruba_lexicon` | 5,181 | eng, pap | One row per (English gloss, AB 2018 form), from the Papiamento Open Data tables: words, closed classes, numbers, calendar, names | CC BY 4.0, derived |
| `calendar_numbers` | 705 | eng, pap, source | AB 2018 weekday, month, holiday and number forms in short contexts ("on Monday" → *riba dialuna*, "October 3, 2024" → *3 di october 2024*, "twenty-nine days" → *bintinuebe dia*) | CC BY 4.0, derived |
| `calnum_check` | 25 | eng, pap, status | Evaluation probe: 16 calendar/number phrases held out of training (`HELDOUT`) plus 9 seen ones (`SEEN`) | CC BY 4.0, derived |
| `native_rulings.tsv` | 1 | pattern, ruling, date, source, note | Native-speaker spelling rulings for the Curaçao→Aruban converter (for example, keep *sera conoci*, "get to know") | CC BY-NC 4.0 (Grapeseed) |

The three ARUBAGOV33-derived tables stay under [CC BY 4.0](https://github.com/ARUBAGOV33/papiamento), the
license of their source: they may be used commercially with attribution to Papiamento Open Data contributors. Everything
else here is CC BY-NC 4.0.

## Caveats

- **`everyday_sentences` is machine-written and unreviewed.** Claude (Anthropic) wrote the Papiamento side
  (and, for 761 of the 806 rows, the English side too), restricting itself to the AB 2018 word list: 98.0% of the
  Papiamento word tokens are in the AB 2018 lexicon. **A native speaker has not reviewed it yet.** The
  `confidence` column flags the rows Claude was unsure of: 718 `high`, 87 `medium`, 1 `low`. Medium and low rows
  explain the doubt in `notes` (e.g. "*haya falta* for miss; *extraña* not in AB 2018"). For training, consider
  only the `high` rows, and do not treat the test split as a gold benchmark.
- **`source`** is `claude_original` (both sides written by Claude) or `tatoeba_en` (English sentence from
  [Tatoeba](https://tatoeba.org), CC BY 2.0 FR; Papiamento by Claude).
- **Split:** 80/10/10 by pair id with a fixed seed (`nmt/build_hf_everyday.py`).
- **Not included yet:** StoryWeaver Papiamento (Aruba) children's books (CC BY 4.0). We have the book list and
  text, but no aligned English–Papiamento sentence pairs yet. TODO: add a `storyweaver` config with per-book
  attribution once the pairs are aligned.
- **`aruba_lexicon` glosses are mostly machine drafts.** Most of the English glosses in the upstream word
  table are machine-translated drafts (status `draft`), not reviewed translations. Use them as hints, not as gold
  translations.
- **`calendar_numbers` contexts are templated.** The Papiamento forms come from the AB 2018 tables. The carrier
  words (*riba, tur, den, di, dia, aña, pasa, awe ta*) were chosen by us and are all AB 2018 words; the phrases
  were not written by a native speaker.

## What is NOT in this dataset, and why

These were used in the project but are not ours to redistribute:
- **Mined NLLB bitext from OPUS:** ODC-By, but bound by the terms of the original web pages.
- **QED subtitles:** research-only licence.
- **gobierno.aw pages:** all rights reserved except law texts.
- **local news site:** © the publisher.
- **Newspaper and archive OCR text,** and the search index built from them.
- **FLORES-200 and SIB-200:** CC BY-SA 4.0. Get them from the upstream sources.

## Training data and what is released

- **What is released:** the files listed above: Claude-written sentence pairs (45 English sentences from
  Tatoeba), tables derived from the openly licensed ARUBAGOV33 data, and the native-speaker spelling rulings. No
  third-party text under restrictive terms is included (see the previous section). The author's early hand-made
  word pairs, which were used in training, are not released.
- **Rebuild the rest:** the [dataset recipe](https://huggingface.co/datasets/grapeseed-tech/papiamento-aruba-recipe) points to every other corpus we used (mined NLLB pairs by row number, news
  and archive.org items by URL or identifier, gobierno.aw page pairs by URL), without their text.
- **Removal:** If you hold rights in any of the training sources and want a model removed or retrained without your material, open an issue at https://github.com/ManoloTonto1/Papiamento-ML/issues. We act on removal requests.

## Attribution

`aruba_lexicon`, `calendar_numbers` and `calnum_check` are derived from: "Papiamento Open Data contributors,
https://github.com/ARUBAGOV33/papiamento, CC BY 4.0". That work is based on AB 2018 no. 68, a law text.

`everyday_sentences`: Papiamento (and most English) written by Claude (Anthropic). The 45 rows with
`source = tatoeba_en` use English sentences from Tatoeba (https://tatoeba.org), CC BY 2.0 FR.

## Citation

```bibtex
@misc{ab2018,
  title        = {Landsverordening schrijfwijze Papiamento},
  howpublished = {Afkondigingsblad van Aruba 2018 no. 68},
  year         = {2018}
}
@article{nllb2022,
  title   = {No Language Left Behind: Scaling Human-Centered Machine Translation},
  author  = {{NLLB Team} and Costa-juss{\`a}, Marta R. and others},
  journal = {arXiv preprint arXiv:2207.04672},
  year    = {2022}
}
@article{goyal2022flores,
  title   = {The {FLORES}-101 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation},
  author  = {Goyal, Naman and Gao, Cynthia and Chaudhary, Vishrav and others},
  journal = {Transactions of the Association for Computational Linguistics},
  volume  = {10}, pages = {522--538}, year = {2022}
}
@inproceedings{imani2023glot500,
  title     = {Glot500: Scaling Multilingual Corpora and Language Models to 500 Languages},
  author    = {Imani, Ayyoob and Lin, Peiqin and Kargaran, Amir Hossein and others},
  booktitle = {Proceedings of ACL 2023},
  year      = {2023}
}
```
