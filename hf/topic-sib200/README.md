---
license: cc-by-sa-4.0
language:
- pap
base_model: cis-lmu/glot500-base
pipeline_tag: text-classification
library_name: transformers
datasets:
- Davlan/sib200
tags:
- papiamento
- topic-classification
- sib-200
- glot500
metrics:
- accuracy
- f1
---

# Glot500 topic classifier for Papiamento (SIB-200)

> **Made by [Grapeseed](https://www.grapeseed.nl).** Part of Grapeseed's Aruban Papiamento collection.
> This one model is CC BY-SA 4.0 (required by its SIB-200 training data), so it may be used commercially under
> those terms. The other models and datasets in the collection are non-commercial; for those, ask via https://www.grapeseed.nl/contact.

A fine-tune of [cis-lmu/glot500-base](https://huggingface.co/cis-lmu/glot500-base) (Apache-2.0) on the Papiamento
(`pap_Latn`) portion of [SIB-200](https://huggingface.co/datasets/Davlan/sib200). It assigns one of 7 topics:

`entertainment`, `geography`, `health`, `politics`, `science/technology`, `sports`, `travel`

It is trained only on SIB-200, so it is released under **CC BY-SA 4.0**, the same licence as SIB-200 and the
FLORES-200 sentences it is built on.

## Usage

Tested on CPU with `transformers` 5.24. Glot500's tokenizer also needs `sentencepiece` and `protobuf`:

```python
from transformers import pipeline

clf = pipeline("text-classification", model="grapeseed-tech/glot500-papiamento-sib200-topic", top_k=3)
print(clf("E seleccion di futbol di Aruba a gana su prome wega di e torneo."))
# [[{'label': 'sports', 'score': 0.940}, {'label': 'politics', 'score': 0.016}, {'label': 'entertainment', 'score': 0.013}]]
```

## Intended use and limits

- For: coarse topic tagging of Papiamento sentences and short paragraphs, and as a baseline for SIB-200 research.
- **The training text is Curaçao spelling.** The SIB-200 sentences are FLORES-200 translations in Curaçao
  spelling (*ku, i, -shon*). Aruban-spelling input works but was not part of training.
- **The training text is Wikipedia-style.** SIB-200 sentences are encyclopaedic and news-like. Chat, social
  media and very short inputs are out of domain.
- **7 broad topics only.** For Aruban news sections, a separate classifier exists, but it is not released for
  licensing reasons.

## Training

- **Data:** SIB-200 `pap_Latn`, 701 train, 99 dev and 204 test sentences.
- **Script:** `nmt/train_sib200.py`, with its defaults: 10 epochs, lr 3e-5, batch 16; the best epoch is chosen
  by dev accuracy.

## Evaluation

SIB-200 `pap_Latn` test set (n = 204):

| model | accuracy | macro-F1 |
|---|---|---|
| FacebookAI/xlm-roberta-base, same recipe | 81.4% | 0.809 |
| **this model (glot500-base)** | **83.3%** | **0.819** |

## Known weak spots

- **The test set is small** (204 sentences), so a single run's score can move a few points with the seed.
- **No per-class breakdown yet.** Only overall accuracy and macro-F1 were recorded for this run.
- **Curaçao-spelling training data.** Aruban spelling is not covered by the training data (see above).

## Training data and licences

| source | licence |
|---|---|
| [SIB-200](https://huggingface.co/datasets/Davlan/sib200), `pap_Latn` | CC BY-SA 4.0 (dataset metadata). The card prose also says "CC 4.0 Commercial"; we follow the CC BY-SA 4.0 licence of the FLORES-200 sentences it is built on. |
| [cis-lmu/glot500-base](https://huggingface.co/cis-lmu/glot500-base) (base model) | Apache-2.0 |

## Training data and what is released

- **Trained on:** the Papiamento part of SIB-200 only (701 training sentences, CC BY-SA 4.0).
- **What is released:** the model weights and this card. The SIB-200 sentences are not included; get them from
  [Davlan/sib200](https://huggingface.co/datasets/Davlan/sib200).
- **Removal:** If you hold rights in any of the training sources and want a model removed or retrained without your material, open an issue at https://github.com/ManoloTonto1/Papiamento-ML/issues. We act on removal requests.

## Citation

```bibtex
@inproceedings{adelani2024sib200,
  title     = {{SIB}-200: A Simple, Inclusive, and Big Evaluation Dataset for Topic Classification in
               200+ Languages and Dialects},
  author    = {Adelani, David Ifeoluwa and Liu, Hannah and Shen, Xiaoyu and others},
  booktitle = {Proceedings of EACL 2024},
  year      = {2024}
}
@inproceedings{imani2023glot500,
  title     = {Glot500: Scaling Multilingual Corpora and Language Models to 500 Languages},
  author    = {Imani, Ayyoob and Lin, Peiqin and Kargaran, Amir Hossein and Severini, Silvia and
               Jalili Sabet, Masoud and Kassner, Nora and Ma, Chunlan and Schmid, Helmut and
               Martins, Andr{\'e} and Yvon, Fran{\c{c}}ois and Sch{\"u}tze, Hinrich},
  booktitle = {Proceedings of ACL 2023},
  pages     = {1082--1117},
  year      = {2023}
}
@article{nllb2022,
  title   = {No Language Left Behind: Scaling Human-Centered Machine Translation},
  author  = {{NLLB Team} and Costa-juss{\`a}, Marta R. and others},
  journal = {arXiv preprint arXiv:2207.04672},
  year    = {2022},
  note    = {Introduces FLORES-200, the source of the SIB-200 sentences}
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
  note         = {Official Aruban spelling, referenced for the spelling caveat above}
}
```
