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

> **Made by [Grapeseed](https://www.grapeseed.nl).** Free for education, research and personal use under
> [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): credit Grapeseed and link back here.
> **Commercial use needs a separate license from Grapeseed**: ask via https://www.grapeseed.nl/contact.

A fine-tune of [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M)
for **Papiamento → English**. It reads both Aruban (*cu, y, haci*) and Curaçao (*ku, i, hasi*) spelling.

Recommended direction: **pap_Latn → eng_Latn**. For English → Papiamento in Aruban spelling, use the companion
model [`grapeseed-tech/nllb-600m-papiamento-aruba-en2pap`](https://huggingface.co/grapeseed-tech/nllb-600m-papiamento-aruba-en2pap).

> **Non-commercial.** The base model is CC-BY-NC-4.0, so this fine-tune is too.
> Meta's card also states that "NLLB-200 is a research model and is not released for production deployment"
> and that its translations "can not be used as certified translations". The same applies here.

## Usage

Tested on CPU with `transformers` 5.24 (outputs below are copied from that run):

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

repo = "grapeseed-tech/nllb-600m-papiamento-aruba-pap2en"
tok = AutoTokenizer.from_pretrained(repo, src_lang="pap_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(repo)
batch = tok(["Bon dia, con ta bai?", "E oficina ta cera riba diasabra."], return_tensors="pt", padding=True)
out = model.generate(**batch, forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"), num_beams=4, max_length=256)
print(tok.batch_decode(out, skip_special_tokens=True))
# ['Good morning, how are you?', 'The office is closed on Saturday.']
```

The `forced_bos_token_id` for `eng_Latn` is required. Both Aruban (*cu, y, -cion*) and Curaçao (*ku, i, -shon*)
spelling are accepted as input.

Command line, from a clone of the project repository (one line in, one line out):

```bash
git clone https://github.com/ManoloTonto1/Papiamento-ML
echo "Bon dia, con ta bai?" | python Papiamento-ML/nmt/translate_cli.py \
    --model grapeseed-tech/nllb-600m-papiamento-aruba-pap2en --src pap --tgt eng
# Good morning, how are you?
```

## Intended use and limits

- For: understanding Aruban and Curaçao Papiamento text (news, messages, signage), learning tools, and research.
- Not for: legal, medical or official translation without human review.

## Training

Both directions are trained in one model, with the 256k-token embedding frozen (bf16, Adafactor):

1. **Stage 1:** NLLB mined English–Papiamento bitext from OPUS. Of the top 1M pairs, we kept the best
   200k by dual conditional cross-entropy and trained 6,000 steps (about 96k pairs, lr 1e-4).
2. **Stage 2:** 3 epochs at lr 3e-5; the best checkpoint by dev loss was at step 400 (dev loss 1.398), about
   0.9 epochs. Data:
   - Tatoeba, translatewiki and Wikimedia pairs from OPUS;
   - 391 hand-made Aruban word and phrase pairs from the author, oversampled 10x.

3. **Round 3 (v1, current, 2026-12-01):** 1 epoch (1,834 steps, lr 3e-5) from v0 on 58,682 training examples:
   ~1,900 Claude-written sentence pairs in AB 2018 spelling (oversampled 2x) plus 330 questions and requests
   (4x), 351 weekday and number templates (2x), 622 pairs aligned from gobierno.aw, the clean stage-2 corpora, and
   a 20k replay sample of stage 1. No back-translated data (its English side is synthetic), no QED and none of the
   author's early hand-made pairs. We release the lowest-dev-loss checkpoint, which is also the best on the tests below.

In a development comparison, starting stage 2 from stage 1 instead of from the base model helped on
sentences: FLORES pap→eng 49.1 vs 48.3 BLEU. That comparison was run before the QED rows were removed.

## Evaluation

Scores are BLEU / chrF++ from sacreBLEU, with beam search 4.

**v1 (round 3) vs v0**, pap→eng:

| test | v0 | **v1** |
|---|---|---|
| everyday sentences test (81, held out) | 66.5 / 77.3, exact 38% | **77.8 / 85.3, exact 53%** |
| FLORES-200 devtest (1,012) | 49.4 / 69.6 | **49.5 / 70.3** |

v1 reads weekday phrases correctly ("Diaranson mainta mi tin cita cu dokter." → "On Wednesday morning I have an
appointment with the doctor."). The tables below were measured on v0.

**FLORES-200 devtest** (1,012 sentences):

| model | pap→eng | eng→pap |
|---|---|---|
| NLLB-600M zero-shot | 43.8 / 65.1 | 25.5 / 51.0 |
| stage 1 only | 48.8 / 69.5 | 23.6 / 50.5 |
| **this model** | **49.4 / 69.6** | **26.1 / 52.4** |

**Author's word-level test** (300 items, 96% are 1–3 words; not released). "norm" means lowercased with punctuation removed.

| model | pap→eng | pap→eng norm | pap→eng exact | eng→pap |
|---|---|---|---|---|
| zero-shot | 12.8 / 42.7 | 12.6 / 42.9 | 18.0% | 15.8 / 37.2 |
| **this model** | **24.5 / 48.7** | **24.6 / 49.6** | **38.7%** | 27.2 / 45.4 |

Split by item length, pap→eng: 17.3 / 48.5 on ≤3 words (n=289) and 25.5 / 53.7 on >3 words (n=11).

Caveat: the author's split is word-level. 103 of the 391 training pairs share one side with a dev or test item
(never the identical pair). That affects 69 of the 300 test items (23%), so these scores are somewhat optimistic.

For eng→pap scores, the calendar/number check and the Aruban lexicon rate, see the en2pap model card. This
model's eng→pap output is only 79–80% AB 2018 vocabulary.

## Known weak spots

- **Dated word choices.** *meneer di scol* (male teacher) → "schoolmaster" instead of "school teacher".
- **Single words are ambiguous.** Without context the model often picks a valid but different sense, or copies
  the word: *baratiljo* → "barley" (bargain), *grita* → "scream" (bleat), *cohe* → "cohe" (catch).
- **Rare Aruban words get paraphrased** rather than translated (*aparato pa saca portret* → "device for taking
  portraits" instead of "camera").
- **Long multi-sentence inputs** can drop a trailing sentence; translate one sentence at a time.
- **eng→pap is not recommended with this model.** It writes Curaçao weekday and month spellings and sometimes
  the wrong weekday (FLORES "On Monday" → *Diahuebs*, which is Thursday).

## Training data

| source | used for | license |
|---|---|---|
| [NLLB mined bitext (OPUS)](https://opus.nlpl.eu/NLLB/corpus/version/NLLB) eng–pap | stage 1 | ODC-By 1.0, plus the terms of the original web sources |
| [Tatoeba (OPUS)](https://opus.nlpl.eu/Tatoeba/corpus/version/Tatoeba) | stage 2 | CC BY 2.0 FR |
| [translatewiki (OPUS)](https://opus.nlpl.eu/translatewiki/corpus/version/translatewiki) | stage 2 | CC BY 3.0 |
| [wikimedia (OPUS)](https://opus.nlpl.eu/wikimedia/corpus/version/wikimedia) | stage 2 | CC BY-SA 4.0 |
| a small set of the author's early hand-made pairs | stage 2 (v0 only; not added again in v1) | not released |
| English–Papiamento pairs aligned from gobierno.aw | round 3 (v1) | text not released |
| Sentence pairs written by Claude (Anthropic) in AB 2018 spelling | round 3 (v1) | 806 of them released in the [dataset](https://huggingface.co/datasets/grapeseed-tech/papiamento-aruba-pairs) |
| Generated weekday and number templates | round 3 (v1) | built from the AB 2018 tables |

FLORES-200 was used only for evaluation. The AB 2018 tables
([Papiamento Open Data](https://github.com/ARUBAGOV33/papiamento), CC BY 4.0) were used only for the lexicon-rate
metric.

Not used: QED subtitles (research-only licence). v0 did not use the pages we collected from gobierno.aw; v1 uses
622 aligned sentence pairs from them, under the weights-only release policy. The NLLB web crawl used in stage 1 does include about 190 sentences from gobierno.aw, as does the
NLLB base model's own training data.

**Note on the web crawl.** The public NLLB mined corpus (ODC-By) that this model was fine-tuned on contains about 0.1% sentences that also appear on gobierno.aw. No gobierno.aw pairs we collected ourselves were used. The owner accepted this on 2026-11-30, as it applies to any NLLB fine-tune.

## Training data and what is released

- **Trained on:** English–Papiamento sentence pairs from public corpora (NLLB web-mined pairs, Tatoeba,
  translatewiki, wikimedia) and a small set of the author's early hand-made pairs (not released; details in the table above). The NLLB web crawl
  includes some sentences from gobierno.aw.
- **What is released:** only the model weights and this card. No training text is included.
- **Rebuild the training data:** the [dataset recipe](https://huggingface.co/datasets/grapeseed-tech/papiamento-aruba-recipe) lists every mined pair by row number, with a script that rebuilds it
  from allenai/nllb. The other corpora are public downloads from OPUS.
- **Removal:** If you hold rights in any of the training sources and want a model removed or retrained without your material, open an issue at https://github.com/ManoloTonto1/Papiamento-ML/issues. We act on removal requests.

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
