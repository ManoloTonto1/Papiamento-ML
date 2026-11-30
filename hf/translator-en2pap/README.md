---
license: cc-by-nc-4.0
language:
- en
- pap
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

# NLLB-200 600M fine-tuned for English → Papiamento (Aruban spelling)

A fine-tune of [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) that
translates **English into Papiamento as written in Aruba** (AB 2018 spelling: *cu, y, haci, -cion*), not the
Curaçao/Bonaire spelling (*ku, i, hasi, -shon*) that dominates Papiamentu text on the web.

Recommended direction: **eng_Latn → pap_Latn**. The model can also translate pap→eng, but the companion model
[`<hf-user>/nllb-600m-papiamento-aruba-pap2en`](https://huggingface.co/<hf-user>/nllb-600m-papiamento-aruba-pap2en)
is better at that on our word-level test (see the table below).

> **Non-commercial.** The base model is CC-BY-NC-4.0, so this fine-tune is too.
> Meta's card also states that "NLLB-200 is a research model and is not released for production deployment"
> and that its translations "can not be used as certified translations". The same applies here.

## Usage

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

repo = "<hf-user>/nllb-600m-papiamento-aruba-en2pap"
tok = AutoTokenizer.from_pretrained(repo, src_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(repo)
batch = tok(["On Monday the minister visited San Nicolas."], return_tensors="pt")
out = model.generate(**batch, forced_bos_token_id=tok.convert_tokens_to_ids("pap_Latn"), num_beams=4, max_length=256)
print(tok.batch_decode(out, skip_special_tokens=True))
```

Our app also runs the output through a rule-based Curaçao→Aruban spelling converter (`to_aruban`, in the
project repository). It only ever outputs forms found in the AB 2018 word list. The numbers below show the
model with and without it.

## Intended use and limits

- For: drafting and understanding everyday Aruban Papiamento, learning tools, and research on low-resource MT.
- Not for: legal, medical or official translation without a fluent human checking the result.
- Short inputs (single words, dictionary entries) are much harder than full sentences; see the scores.

## Training

Three steps, all with the 256k-token embedding frozen (bf16, Adafactor, one model, both directions):

1. **Stage 1:** NLLB mined English–Papiamento bitext from OPUS. Of the top 1M pairs, we kept the best
   200k by dual conditional cross-entropy and trained 6,000 steps (about 96k pairs).
2. **Stage 2:** 3 epochs; the best checkpoint by dev loss was at step 400, about 0.9 epochs. Data:
   - Tatoeba, translatewiki and Wikimedia pairs from OPUS;
   - 391 hand-made Aruban word and phrase pairs from the author, oversampled 10x.
   This is the pap→eng companion model.
3. **Round 2b:** 1 epoch from the stage-2 model, on a mix where every Papiamento side was converted to Aruban
   spelling first:
   - the stage-2 data;
   - AB 2018 calendar and number phrases, oversampled 3x;
   - a 20k sample of the stage-1 data with mispaired or missing weekdays removed.

Hyperparameters: lr 3e-5 (stage 1: 1e-4), effective batch 32, max length 128.

## Evaluation

Scores are BLEU / chrF++ from sacreBLEU, with beam search 4.

**FLORES-200 devtest** (1,012 sentences; the references use Curaçao spelling, so eng→pap is penalised for
writing Aruban spelling):

| model | pap→eng | eng→pap |
|---|---|---|
| NLLB-600M zero-shot | 43.8 / 65.1 | 25.5 / 51.0 |
| companion pap2en model | 49.1 / 69.4 | 26.0 / 52.2 |
| **this model** | **49.4 / 69.8** | 17.6 / 46.5 |

**Author's own word-level test** (300 items, 96% are 1–3 words, Aruban spelling).
"norm" means lowercased with punctuation removed.

| model | pap→eng | eng→pap | eng→pap norm | eng→pap exact |
|---|---|---|---|---|
| zero-shot | 12.8 / 42.7 | 15.8 / 37.2 | 18.4 / 38.1 | 20.0% |
| companion pap2en model | **26.5 / 48.3** | 25.7 / 46.2 | 27.7 / 46.5 | 31.3% |
| **this model** | 19.8 / 46.7 | **33.1 / 47.4** | **36.8 / 48.0** | 30.7% |

Caveat: the author's train/dev/test split is word-level. 103 of the 391 training pairs share one side with a
dev or test item (never the identical pair, e.g. train "altogether → tur hunto" vs test "altogether → en todo").
That affects 69 of the 300 test items (23%), so these scores are somewhat optimistic for those items.

**Calendar/number check** (25 items, 16 of them held out from training; AB 2018 forms), eng→pap:

| model | raw | after `to_aruban` |
|---|---|---|
| companion pap2en model | 11.4 / 45.7, exact 8% | 51.7 / 72.6 |
| **this model** | **77.7 / 85.9, exact 68%** | **90.4 / 93.0** |

**Aruban lexicon rate**: the share of eng→pap output tokens found in the AB 2018 word list, raw → after
`to_aruban`. Names and loanwords missing from the list count as misses, so this is a lower bound.

| model | own test | FLORES devtest | calendar check |
|---|---|---|---|
| zero-shot | 76.5 → 82.1% | 75.9 → 85.4% | n/a |
| companion pap2en model | 81.5 → 85.2% | 78.3 → 86.4% | 68.6 → 94.1% |
| **this model** | 82.8 → 83.3% | 86.4 → 86.6% | 91.7 → 97.9% |

## Known weak spots

- **Some weekday and number forms are still wrong.** Bare weekdays sometimes come out in Curaçao spelling
  ("Monday" → *djaluna*, "Today is Thursday." → *Awe ta djaweps*); `to_aruban` fixes these. "ninety-nine" →
  *noventinuebe* (should be *nobentinuebe*); "one and a half" → *un y mei* (AB 2018: *un y mey*).
- **Spanish creeps in** (*señalando*, *haciendo*), and English names are left untranslated ("Swedish Academy").
- **Single words are ambiguous.** Without context the model often picks a valid but different sense (e.g.
  *grita* → "shout" instead of "bleat").
- **Long multi-sentence inputs** occasionally lose a clause. Translate one sentence at a time.
- **Formal and administrative register** is the weakest area for Aruban spelling, because most training text
  is Curaçao news and religious text.

## Training data

| source | used for | license |
|---|---|---|
| [NLLB mined bitext (OPUS)](https://opus.nlpl.eu/NLLB/corpus/version/NLLB) eng–pap | stages 1, 2b | ODC-By 1.0, plus the terms of the original web sources |
| [Tatoeba (OPUS)](https://opus.nlpl.eu/Tatoeba/corpus/version/Tatoeba) | stages 2, 2b | CC BY 2.0 FR |
| [translatewiki (OPUS)](https://opus.nlpl.eu/translatewiki/corpus/version/translatewiki) | stages 2, 2b | CC BY 3.0 |
| [wikimedia (OPUS)](https://opus.nlpl.eu/wikimedia/corpus/version/wikimedia) | stages 2, 2b | CC BY-SA 4.0 |
| author's own Aruban word pairs | stages 2, 2b | released with the [dataset](https://huggingface.co/datasets/<hf-user>/papiamento-aruba-pairs) |
| [Papiamento Open Data](https://github.com/ARUBAGOV33/papiamento) (AB 2018 calendar, numbers, lexicon) | stage 2b and the spelling converter | CC BY 4.0 |

FLORES-200 and SIB-200 were used only for evaluation.

<!-- RELEASE BLOCKER: the current round2b checkpoint was ALSO trained on 22 QED pairs (research-only licence)
and 554 gobierno.aw pairs (all rights reserved). Retrain without them before publishing; see hf/LICENSES.md.
Delete this comment once the clean checkpoint is in place and the numbers above are updated. -->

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
  note         = {Official Aruban spelling of Papiamento; machine-readable tables from Papiamento Open Data
                  contributors, https://github.com/ARUBAGOV33/papiamento, CC BY 4.0}
}
@inproceedings{tiedemann2012opus,
  title     = {Parallel Data, Tools and Interfaces in {OPUS}},
  author    = {Tiedemann, J{\"o}rg},
  booktitle = {Proceedings of LREC 2012},
  year      = {2012}
}
```
