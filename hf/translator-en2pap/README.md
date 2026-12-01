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

> **Made by [Grapeseed](https://www.grapeseed.nl).** Free for education, research and personal use under
> [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): credit Grapeseed and link back here.
> **Commercial use needs a separate license from Grapeseed**: ask via https://www.grapeseed.nl/contact.

A fine-tune of [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) that
translates **English into Papiamento as written in Aruba** (AB 2018 spelling: *cu, y, haci, -cion*), not the
Curaçao/Bonaire spelling (*ku, i, hasi, -shon*) that dominates Papiamentu text on the web.

Recommended direction: **eng_Latn → pap_Latn**. The model can also translate pap→eng, but the companion model
[`grapeseed-tech/nllb-600m-papiamento-aruba-pap2en`](https://huggingface.co/grapeseed-tech/nllb-600m-papiamento-aruba-pap2en)
is slightly better at that on our word-level test (see below).

> **Non-commercial.** The base model is CC-BY-NC-4.0, so this fine-tune is too.
> Meta's card also states that "NLLB-200 is a research model and is not released for production deployment"
> and that its translations "can not be used as certified translations". The same applies here.

## Usage

Tested on CPU with `transformers` 5.24 (outputs below are copied from that run):

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

repo = "grapeseed-tech/nllb-600m-papiamento-aruba-en2pap"
tok = AutoTokenizer.from_pretrained(repo, src_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(repo)
batch = tok(["The new hospital is a blessing for our community.", "Where can I apply for a passport?",
             "The office is closed on Saturday."], return_tensors="pt", padding=True)
out = model.generate(**batch, forced_bos_token_id=tok.convert_tokens_to_ids("pap_Latn"), num_beams=4, max_length=256)
print(tok.batch_decode(out, skip_special_tokens=True))
# ['E hospital nobo ta un bendicion pa nos comunidad.', 'Unda mi por aplica pa un paspoort?',
#  'E oficina ta cera riba diasabra.']
```

The `forced_bos_token_id` for `pap_Latn` is required. Without it NLLB may answer in another language.

### Aruban spelling post-processing

The model writes Aruban spelling in our tests, but now and then it can still produce a Curaçao form (*djasabra*
instead of *diasabra*, *sera* instead of *cera*). The project's rule-based converter `to_aruban` fixes those, and it
works on any Papiamento text. It never changes a word that is already in the AB 2018 word list, and only replaces a
word with one that is in the list:

```bash
git clone https://github.com/ManoloTonto1/Papiamento-ML
git clone https://github.com/ARUBAGOV33/papiamento Papiamento-ML/data/raw/arubagov33   # word lists (CC BY 4.0)
```

```python
import sys
sys.path.insert(0, "Papiamento-ML/nmt")
from education import to_aruban

print(to_aruban("E oficina ta sera riba djasabra."))  # E oficina ta cera riba diasabra.
```

Or use the command line (one line in, one line out; `--show_raw` also prints the unconverted output):

```bash
echo "The office is closed on Saturday." | python Papiamento-ML/nmt/translate_cli.py \
    --model grapeseed-tech/nllb-600m-papiamento-aruba-en2pap --src eng --tgt pap --aruban_spelling
# E oficina ta cera riba diasabra.
```

## Intended use and limits

- For: drafting and understanding everyday Aruban Papiamento, learning tools, and research on low-resource MT.
- Not for: legal, medical or official translation without a fluent human checking the result.
- Short inputs (single words, dictionary entries) are much harder than full sentences; see the scores.

## Training

Four steps, all with the 256k-token embedding frozen (bf16, Adafactor, one model, both directions):

1. **Stage 1:** NLLB mined English–Papiamento bitext from OPUS. Of the top 1M pairs, we kept the best
   200k by dual conditional cross-entropy and trained 6,000 steps (about 96k pairs, lr 1e-4).
2. **Stage 2:** 3 epochs at lr 3e-5; the best checkpoint by dev loss was at step 400. Data:
   - Tatoeba, translatewiki and Wikimedia pairs from OPUS;
   - 391 hand-made Aruban word and phrase pairs from the author, oversampled 10x.
   This is the pap→eng companion model.
3. **Aruban round:** 1 epoch (1,803 steps, lr 3e-5) from the stage-2 model, on 28,847 rows where every
   Papiamento side was converted to Aruban spelling first:
   - the stage-2 data;
   - AB 2018 calendar and number phrases, oversampled 3x;
   - a 20k sample of the stage-1 data with mispaired or missing weekdays removed.

   We release the end-of-epoch checkpoint. The lowest dev loss came at step 300, but the dev references
   are only partly Aruban spelling, and the end-of-epoch weights are better on every eng→pap measure below.
   For example, the calendar check scores 96.1 chrF++ at the end of the epoch vs 69.1 at step 300.
   This was released as v0 (2026-11-30).
4. **Round 3 (v1, current, 2026-12-01):** 1 epoch (4,961 steps, lr 3e-5) from v0 on 158,724 training examples.
   No QED data and none of the author's early hand-made pairs. Data:
   - 90k **back-translated** pairs: real Aruban Papiamento sentences (news, archives, government pages)
     translated to English by the pap2en model, tagged `<bt>` and used for English → Papiamento only;
   - ~1,900 sentence pairs written by Claude (Anthropic) in AB 2018 spelling, plus 330 **questions and polite
     requests** (oversampled 4x), because questions were under 3% of the earlier data;
   - 351 generated weekday and number templates (each weekday at the start and end of sentences, in past,
     present and future; numbers twenty to ninety-nine), oversampled 2x;
   - 622 English–Papiamento sentence pairs aligned from gobierno.aw pages;
   - replay of the v0 data: the 20k weekday-filtered mined sample, the calendar and number phrases, the
     stage-2 corpora converted to Aruban spelling, and 3,000 AB 2018 lexicon entries.

   Held out of training: the 81 validation and 81 test sentences of the
   [everyday sentences dataset](https://huggingface.co/datasets/grapeseed-tech/papiamento-aruba-pairs), the
   calendar check, native-speaker corrections, and FLORES. We release the end-of-epoch checkpoint again; it is
   better than the lowest-dev-loss checkpoint (step 500) on every eng→pap test below except FLORES.

Effective batch 32, max length 128.

## Evaluation

Scores are BLEU / chrF++ from sacreBLEU, with beam search 4. "companion" is the pap2en release model.

**v1 (round 3) vs v0**, eng→pap. The weekday and number probes are new sentences, not in any training data;
the output must contain the right Aruban weekday or number word.

| test | v0 | **v1** |
|---|---|---|
| weekday probe (49 sentences, 7 frames × 7 days) | 67% | **100%** |
| number probe (48 sentences, twenty … ninety-nine) | 15% | **92%** |
| everyday sentences test (81) | 60.3 / 75.6, exact 31% | **67.9 / 81.7, exact 37%** |
| native-speaker corrections (2) | 32.8 / 57.5, exact 0 of 2 | **74.2 / 84.8, exact 1 of 2** |
| calendar/number check (25) | **94.6 / 96.1, exact 88%** | 94.0 / 94.5, exact 84% |
| FLORES-200 devtest (1,012, Curaçao-spelling references) | **17.6 / 46.6** | 17.3 / 46.7 |

Examples (v0 → v1): "Where is the nearest pharmacy?" *Donde Esta La Farmacia Mas Cercana?* (Spanish) →
*Unda e botica mas cercano ta?*; "Please speak a little slower." *…un tiki mas lihe* ("faster") →
*…un tiki mas lento*; "can you please open the window?" *Por fabor habri bentana?* →
*Bo por a habri e bentana por fabor?* (the native speaker's version).

The tables below were measured on v0 and are kept for comparison with the zero-shot model.

**FLORES-200 devtest** (1,012 sentences; the references use Curaçao spelling, so eng→pap is penalised for
writing Aruban spelling):

| model | pap→eng | eng→pap |
|---|---|---|
| NLLB-600M zero-shot | 43.8 / 65.1 | 25.5 / 51.0 |
| companion pap2en model | 49.4 / 69.6 | **26.1 / 52.4** |
| **this model** | **49.6 / 70.1** | 17.6 / 46.6 |

**Author's word-level test** (300 items, 96% are 1–3 words, Aruban spelling; not released).
"norm" means lowercased with punctuation removed.

| model | pap→eng | eng→pap | eng→pap norm | eng→pap exact |
|---|---|---|---|---|
| zero-shot | 12.8 / 42.7 | 15.8 / 37.2 | 18.4 / 38.1 | 20.0% |
| companion pap2en model | **24.5 / 48.7** | 27.2 / 45.4 | 29.2 / 45.7 | 29.3% |
| **this model** | 22.1 / 47.8 | **34.8 / 50.1** | **39.3 / 51.0** | **31.7%** |

Caveat: the author's train/dev/test split is word-level. 103 of the 391 training pairs share one side with a
dev or test item (never the identical pair, e.g. train "altogether → tur hunto" vs test "altogether → en todo").
That affects 69 of the 300 test items (23%), so these scores are somewhat optimistic for those items.

**Calendar/number check** (25 items, 16 of them held out from training; AB 2018 forms), eng→pap:

| model | raw | after `to_aruban` |
|---|---|---|
| companion pap2en model | 11.4 / 44.4, exact 8% | 60.0 / 70.4 |
| **this model** | **94.6 / 96.1, exact 88%** | 94.6 / 96.1 |

**Aruban lexicon rate**: the share of eng→pap output tokens found in the AB 2018 word list, raw → after
`to_aruban`. Names and loanwords missing from the list count as misses, so this is a lower bound.

| model | own test | FLORES devtest | calendar check |
|---|---|---|---|
| zero-shot | 76.5 → 82.1% | 75.9 → 85.4% | n/a |
| companion pap2en model | 79.9 → 83.9% | 78.5 → 86.6% | 68.6 → 90.2% |
| **this model** | 80.7 → 81.4% | 86.1 → 86.3% | 98.0 → 98.0% |

## Known weak spots

Fixed in v1: the wrong weekday at the start of long news sentences (FLORES "On Monday, Sara Danius…" was
*Diahuebs*, Thursday; now *Dialuna*), most tens and compound numbers, and Spanish answers to some questions.

- **Subject not repeated after *y*.** "…and ate beef stew" → *y a come…*; natural Aruban is *y mi a come…*.
- **Rare nouns can be swapped.** In one test "beef stew" became *carni sosega* instead of *carni stoba*.
- **A few single-word number forms are off.** "twenty-one" on its own → *bintun* (AB 2018: *bintiun*); inside a
  sentence it is usually right.
- **Spanish creeps in** (*señalando*), English words are left untranslated ("beach", "Swedish Academy"), and
  occasionally a word is anglicised (*averahe* for *promedio*).
- **Single words are ambiguous.** Without context the model often picks a valid but different sense (e.g.
  *grita* → "shout" instead of "bleat").
- **Long multi-sentence inputs** occasionally lose a clause. Translate one sentence at a time.

## Training data

| source | used for | license |
|---|---|---|
| [NLLB mined bitext (OPUS)](https://opus.nlpl.eu/NLLB/corpus/version/NLLB) eng–pap | stage 1, Aruban round | ODC-By 1.0, plus the terms of the original web sources |
| [Tatoeba (OPUS)](https://opus.nlpl.eu/Tatoeba/corpus/version/Tatoeba) | stage 2, Aruban round | CC BY 2.0 FR |
| [translatewiki (OPUS)](https://opus.nlpl.eu/translatewiki/corpus/version/translatewiki) | stage 2, Aruban round | CC BY 3.0 |
| [wikimedia (OPUS)](https://opus.nlpl.eu/wikimedia/corpus/version/wikimedia) | stage 2, Aruban round | CC BY-SA 4.0 |
| a small set of the author's early hand-made pairs | stage 2, Aruban round (v0 only; not added again in v1) | not released |
| Aruban Papiamento news, newspaper archive and government text, back-translated to English | round 3 (v1), eng→pap only | text not released (copyright of the publishers) |
| English–Papiamento pairs aligned from gobierno.aw | round 3 (v1) | text not released |
| Sentence pairs written by Claude (Anthropic) in AB 2018 spelling | round 3 (v1) | 806 of them released in the [dataset](https://huggingface.co/datasets/grapeseed-tech/papiamento-aruba-pairs) |
| Generated weekday and number templates | round 3 (v1) | built from the AB 2018 tables |
| [Papiamento Open Data](https://github.com/ARUBAGOV33/papiamento) (AB 2018 calendar, numbers, lexicon) | Aruban round and the spelling converter | CC BY 4.0 |

Not used:
- **QED subtitles** (research-only licence).
- In v0, **pages we collected from gobierno.aw** were not used. v1 uses 622 aligned sentence pairs from them, and
  monolingual government text for back-translation, under the weights-only release policy below.

FLORES-200 and SIB-200 were used only for evaluation.

**Note on the web crawl.** The public NLLB mined corpus (ODC-By) that this model was fine-tuned on contains about 0.1% sentences that also appear on gobierno.aw. No gobierno.aw pairs we collected ourselves were used. The owner accepted this on 2026-11-30, as it applies to any NLLB fine-tune.

## Training data and what is released

- **Trained on:** English–Papiamento sentence pairs from public corpora (NLLB web-mined pairs, Tatoeba,
  translatewiki, wikimedia), the AB 2018 calendar, number and lexicon tables, Claude-written pairs, and (v1)
  back-translated Aruban news, archive and government text (details in the table above).
- **What is released:** only the model weights and this card. No training text is included: the news,
  newspaper and government text stays with us, and no sentence of it is in this repository.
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
