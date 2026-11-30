---
license: cc-by-nc-4.0
language:
- pap
- en
base_model: facebook/nllb-200-distilled-600M
pipeline_tag: translation
library_name: transformers
tags:
- papiamento
- papiamento-aruba
- aruba
- nllb
- low-resource
metrics:
- bleu
- chrf
---

# NLLB-200 600M fine-tuned for Papiamento → English

A fine-tune of [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M)
for **Papiamento → English**. It reads both Aruban (*cu, y, haci*) and Curaçao (*ku, i, hasi*) spelling.

Recommended direction: **pap_Latn → eng_Latn**. For English → Papiamento in Aruban spelling, use the companion
model [`<hf-user>/nllb-600m-papiamento-aruba-en2pap`](https://huggingface.co/<hf-user>/nllb-600m-papiamento-aruba-en2pap).

> **Non-commercial.** The base model is CC-BY-NC-4.0, so this fine-tune is too.
> Meta's card also states that "NLLB-200 is a research model and is not released for production deployment"
> and that its translations "can not be used as certified translations". The same applies here.

## Usage

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

repo = "<hf-user>/nllb-600m-papiamento-aruba-pap2en"
tok = AutoTokenizer.from_pretrained(repo, src_lang="pap_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(repo)
batch = tok(["Bon dia, con ta bai?"], return_tensors="pt")
out = model.generate(**batch, forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"), num_beams=4, max_length=256)
print(tok.batch_decode(out, skip_special_tokens=True))  # ['Good morning, how are you?']
```

## Intended use and limits

- For: understanding Aruban and Curaçao Papiamento text (news, messages, signage), learning tools, and research.
- Not for: legal, medical or official translation without human review.

## Training

Both directions are trained in one model, with the 256k-token embedding frozen (bf16, Adafactor):

1. **Stage 1:** NLLB mined English–Papiamento bitext from OPUS. Of the top 1M pairs, we kept the best
   200k by dual conditional cross-entropy and trained 6,000 steps (about 96k pairs, lr 1e-4).
2. **Stage 2:** 3 epochs at lr 3e-5; the best checkpoint by dev loss was at step 400, about 0.9 epochs. Data:
   - Tatoeba, translatewiki and Wikimedia pairs from OPUS;
   - 391 hand-made Aruban word and phrase pairs from the author, oversampled 10x.

Stage 1 helps on sentences: FLORES pap→eng goes from 48.3 BLEU (stage 2 from base) to 49.1 BLEU.

## Evaluation

Scores are BLEU / chrF++ from sacreBLEU, with beam search 4.

**FLORES-200 devtest** (1,012 sentences):

| model | pap→eng | eng→pap |
|---|---|---|
| NLLB-600M zero-shot | 43.8 / 65.1 | 25.5 / 51.0 |
| stage 1 only | 48.8 / 69.5 | 23.6 / 50.5 |
| stage 2 from base (no stage 1) | 48.3 / 68.9 | 25.5 / 50.8 |
| **this model** | **49.1 / 69.4** | 26.0 / 52.2 |

**Author's own word-level test** (300 items, 96% are 1–3 words). "norm" means lowercased with punctuation removed.

| model | pap→eng | pap→eng norm | pap→eng exact | eng→pap |
|---|---|---|---|---|
| zero-shot | 12.8 / 42.7 | 12.6 / 42.9 | 18.0% | 15.8 / 37.2 |
| **this model** | **26.5 / 48.3** | **25.8 / 49.0** | **38.3%** | 25.7 / 46.2 |

Split by item length, pap→eng: 18.5 / 47.7 on ≤3 words (n=289) and 26.1 / 53.3 on >3 words (n=11).

Caveat: the author's split is word-level. 103 of the 391 training pairs share one side with a dev or test item
(never the identical pair). That affects 69 of the 300 test items (23%), so these scores are somewhat optimistic.

For eng→pap scores, the calendar/number check and the Aruban lexicon rate, see the en2pap model card. This
model's eng→pap output is only 78–82% AB 2018 vocabulary.

## Known weak spots

- **Single words are ambiguous.** Without context the model often picks a valid but different sense
  (*cohe* → "coat"; *baratiljo* → "barley").
- **Archaic or rare Aruban words get calqued** (*aparato pa saca portret* → "portrait removal apparatus"
  instead of "camera").
- **Long multi-sentence inputs** can drop a trailing sentence.
- **eng→pap is not recommended with this model.** It writes Curaçao weekday and month spellings and sometimes
  the wrong weekday (FLORES "On Monday" → *Diahuebs*, which is Thursday).

## Training data

| source | used for | license |
|---|---|---|
| [NLLB mined bitext (OPUS)](https://opus.nlpl.eu/NLLB/corpus/version/NLLB) eng–pap | stage 1 | ODC-By 1.0, plus the terms of the original web sources |
| [Tatoeba (OPUS)](https://opus.nlpl.eu/Tatoeba/corpus/version/Tatoeba) | stage 2 | CC BY 2.0 FR |
| [translatewiki (OPUS)](https://opus.nlpl.eu/translatewiki/corpus/version/translatewiki) | stage 2 | CC BY 3.0 |
| [wikimedia (OPUS)](https://opus.nlpl.eu/wikimedia/corpus/version/wikimedia) | stage 2 | CC BY-SA 4.0 |
| author's own Aruban word pairs | stage 2 | released with the [dataset](https://huggingface.co/datasets/<hf-user>/papiamento-aruba-pairs) |

FLORES-200 was used only for evaluation. The AB 2018 tables
([Papiamento Open Data](https://github.com/ARUBAGOV33/papiamento), CC BY 4.0) were used only for the lexicon-rate
metric.

<!-- RELEASE BLOCKER: the current checkpoint's stage 2 also contained 22 QED pairs (research-only licence).
Retrain stage 2 without them before publishing; see hf/LICENSES.md. Delete this comment afterwards. -->

## Citation

```bibtex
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
@misc{ab2018,
  title        = {Landsverordening schrijfwijze Papiamento},
  howpublished = {Afkondigingsblad van Aruba 2018 no. 68},
  year         = {2018},
  note         = {Machine-readable tables: Papiamento Open Data contributors,
                  https://github.com/ARUBAGOV33/papiamento, CC BY 4.0}
}
@inproceedings{tiedemann2012opus,
  title     = {Parallel Data, Tools and Interfaces in {OPUS}},
  author    = {Tiedemann, J{\"o}rg},
  booktitle = {Proceedings of LREC 2012},
  year      = {2012}
}
```
