---
# Licence of the author's own pairs is the author's choice. CC BY 4.0 is proposed here; confirm before upload.
license: cc-by-4.0
language:
- pap
- en
task_categories:
- translation
pretty_name: Papiamento (Aruba) word pairs, AB 2018 lexicon and calendar/number phrases
size_categories:
- 1K<n<10K
tags:
- papiamento
- papiamento-aruba
- aruba
- low-resource
configs:
- config_name: own_pairs
  data_files:
  - split: train
    path: data/own_pairs_train.tsv
  - split: validation
    path: data/own_pairs_dev.tsv
  - split: test
    path: data/own_pairs_test.tsv
- config_name: aruba_lexicon
  data_files: data/aruba_lexicon.tsv
- config_name: calendar_numbers
  data_files: data/calendar_numbers.tsv
- config_name: calnum_check
  data_files: data/calnum_check.tsv
---

# Papiamento (Aruba) word pairs, AB 2018 lexicon and calendar/number phrases

Small English–Papiamento resources in **Aruban spelling** (Landsverordening schrijfwijze Papiamento,
AB 2018 no. 68). We used them to fine-tune and evaluate the
[en2pap](https://huggingface.co/<hf-user>/nllb-600m-papiamento-aruba-en2pap) and
[pap2en](https://huggingface.co/<hf-user>/nllb-600m-papiamento-aruba-pap2en) translators.

## Files

All files are tab-separated, UTF-8, with a header row.

| config / file | rows | columns | what it is | license |
|---|---|---|---|---|
| `own_pairs` (train / validation / test) | 391 / 100 / 300 | eng, pap | Hand-made Aruban word and short-phrase pairs by the dataset author. 96% are 1–3 words. | CC BY 4.0 (author; to be confirmed) |
| `aruba_lexicon` | 5,181 | eng, pap | One row per (English gloss, AB 2018 form), from the Papiamento Open Data tables: words, closed classes, numbers, calendar, names | CC BY 4.0, derived |
| `calendar_numbers` | 705 | eng, pap, source | AB 2018 weekday, month, holiday and number forms in short contexts ("on Monday" → *riba dialuna*, "October 3, 2024" → *3 di october 2024*, "twenty-nine days" → *bintinuebe dia*) | CC BY 4.0, derived |
| `calnum_check` | 25 | eng, pap, status | Evaluation probe: 16 calendar/number phrases held out of training (`HELDOUT`) plus 9 seen ones (`SEEN`) | CC BY 4.0, derived |
| `native_rulings.tsv` | 1 | pattern, ruling, date, source, note | Native-speaker spelling rulings for the Curaçao→Aruban converter (for example, keep *sera conoci*, "get to know") | CC BY 4.0 (author) |

## Caveats

- **Overlapping splits in `own_pairs`.** The split is word-level. 103 of the 391 training pairs share one side
  with a validation or test item, though never the identical pair: e.g. train "altogether → tur hunto" vs test
  "altogether → en todo". 69 of the 300 test items (23%) and 20 of the 100 validation items are affected. If you
  need a strictly disjoint benchmark, deduplicate by side.
- **A few references in `own_pairs` use Curaçao spelling** (e.g. *wesu*, where AB 2018 has *weso*). The
  spelling review was ongoing when this was released.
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

- **What is released:** the files listed above, which are the author's own pairs and tables derived from the
  openly licensed ARUBAGOV33 data. No third-party text is included (see the previous section).
- **Rebuild the rest:** the [dataset recipe](https://huggingface.co/datasets/<hf-user>/papiamento-aruba-recipe) points to every other corpus we used (mined NLLB pairs by row number, news
  and archive.org items by URL or identifier, gobierno.aw page pairs by URL), without their text.
- **Removal:** If you hold rights in any of the training sources and want a model removed or retrained without your material, open an issue at https://github.com/ManoloTonto1/Papiamento-ML/issues. We act on removal requests.

## Attribution

`aruba_lexicon`, `calendar_numbers` and `calnum_check` are derived from: "Papiamento Open Data contributors,
https://github.com/ARUBAGOV33/papiamento, CC BY 4.0". That work is based on AB 2018 no. 68, a law text.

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
