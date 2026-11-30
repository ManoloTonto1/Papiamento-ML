---
# PUBLISHING BLOCKED: trained on local news site articles (© the publisher, all rights reserved).
# Do not upload until the publisher has given written permission. See hf/LICENSES.md.
license: other
license_name: pending-rights-clearance
language:
- pap
base_model: cis-lmu/glot500-base
pipeline_tag: text-classification
library_name: transformers
tags:
- papiamento
- papiamento-aruba
- aruba
- news
- topic-classification
- glot500
metrics:
- accuracy
- f1
---

# Glot500 news-topic classifier for Aruban Papiamento

A fine-tune of [cis-lmu/glot500-base](https://huggingface.co/cis-lmu/glot500-base) (Apache-2.0) that assigns one
of 10 news sections to a Papiamento article or paragraph. The labels are the sections of an Aruban news site:

`Arte & Entretenimento`, `Corte`, `Den Perspectiva`, `Deporte`, `Internacional`, `Local`, `Loteria`,
`Obituario`, `Politica`, `Suceso`

## Usage

Tested on CPU with `transformers` 5.24. Glot500's tokenizer also needs `sentencepiece` and `protobuf`:

```python
from transformers import pipeline

clf = pipeline("text-classification", model="<hf-user>/glot500-papiamento-news-topic", top_k=3)
print(clf("E seleccion di futbol di Aruba a gana su prome wega di e torneo."))
# [[{'label': 'Deporte', 'score': 0.888}, {'label': 'Local', 'score': 0.074}, {'label': 'Internacional', 'score': 0.011}]]
```

For news articles, feed the title, then the start of the body. Training used the title plus the first 400 tokens.

## Intended use and limits

- For: routing and tagging Aruban Papiamento news-like text, search filters, and corpus exploration.
- Not for: content moderation or any decision about people.
- The labels follow one newspaper's editorial sections. `Local` is a catch-all (59% of test posts), and
  `Politica` vs `Local` and `Internacional` vs `Local` overlap heavily.

## Training

- **Data:** 13,500 posts from an Aruban news site, published up to January 2025. "Region" was merged into
  `Internacional` and "Carnaval" into `Arte & Entretenimento`; "Featured", "Uncategorized" and "Video" were dropped.
- **Split by date:** 10,353 train, 670 dev, 1,340 test, where test is the newest posts (from 2025-01-27).
  `Local` was capped at 4,000 training examples.
- **Settings:** 3 epochs, lr 3e-5, batch 16, max length 512.

## Evaluation

**Held-out newest posts** (n = 1,340):

| metric | value |
|---|---|
| accuracy | 77.8% |
| macro-F1 | 0.750 |
| macro-F1, excluding template-like sections (Loteria, Obituario, Den Perspectiva) | 0.694 |
| majority-class baseline (accuracy) | 59.5% |
| dev macro-F1 | 0.820 |

Per class (precision / recall / F1):

| label | P | R | F1 | n |
|---|---|---|---|---|
| Arte & Entretenimento | 0.53 | 0.74 | 0.62 | 69 |
| Corte | 0.72 | 0.90 | 0.80 | 20 |
| Den Perspectiva | 1.00 | 0.89 | 0.94 | 44 |
| Deporte | 0.71 | 0.82 | 0.76 | 38 |
| Internacional | 0.58 | 0.29 | 0.39 | 52 |
| Local | 0.89 | 0.75 | 0.81 | 797 |
| Loteria | 0.99 | 0.91 | 0.95 | 90 |
| Obituario | 1.00 | 1.00 | 1.00 | 89 |
| Politica | 0.39 | 0.84 | 0.54 | 83 |
| Suceso | 0.58 | 0.90 | 0.71 | 58 |

**Zero-shot transfer to SIB-200** (Papiamento, Curaçao spelling; the 74 items whose topic maps to one of our
labels): accuracy 89.2%, macro-F1 0.887.

## Known weak spots

- **`Internacional` recall is low (0.29).** Foreign news written from an Aruban angle is usually labelled `Local`.
- **`Politica` precision is low (0.39).** Local news that mentions ministers tends to get `Politica`.
- **The model may key on the site's own boilerplate.** That's why we also report the score without the
  template-like sections. Other outlets' house style will lower accuracy.
- **Trained on Aruban spelling.** It works on Curaçao spelling (see SIB-200) but was not tuned for it.

## Training data

| source | license |
|---|---|
| Local news site posts (titles, excerpts and body text) | © the publisher, all rights reserved. **Permission needed before release.** |
| [SIB-200](https://huggingface.co/datasets/Davlan/sib200), Papiamento (evaluation only) | CC BY-SA 4.0 |

A publishable alternative, if permission is not given: the SIB-200 topic classifier
(`checkpoints/sib200_glot500-base`; 7 SIB-200 topics, test accuracy 83.3% and macro-F1 0.819 on n = 204).
It is trained only on CC BY-SA 4.0 data, so it could be released under CC BY-SA 4.0.

## Citation

```bibtex
@inproceedings{imani2023glot500,
  title     = {Glot500: Scaling Multilingual Corpora and Language Models to 500 Languages},
  author    = {Imani, Ayyoob and Lin, Peiqin and Kargaran, Amir Hossein and Severini, Silvia and
               Jalili Sabet, Masoud and Kassner, Nora and Ma, Chunlan and Schmid, Helmut and
               Martins, Andr{\'e} and Yvon, Fran{\c{c}}ois and Sch{\"u}tze, Hinrich},
  booktitle = {Proceedings of ACL 2023},
  pages     = {1082--1117},
  year      = {2023}
}
@inproceedings{adelani2024sib200,
  title     = {{SIB}-200: A Simple, Inclusive, and Big Evaluation Dataset for Topic Classification in
               200+ Languages and Dialects},
  author    = {Adelani, David Ifeoluwa and Liu, Hannah and Shen, Xiaoyu and others},
  booktitle = {Proceedings of EACL 2024},
  year      = {2024}
}
@article{nllb2022,
  title   = {No Language Left Behind: Scaling Human-Centered Machine Translation},
  author  = {{NLLB Team} and Costa-juss{\`a}, Marta R. and others},
  journal = {arXiv preprint arXiv:2207.04672},
  year    = {2022},
  note    = {Source of the FLORES-200 sentences that SIB-200 is built on}
}
@misc{ab2018,
  title        = {Landsverordening schrijfwijze Papiamento},
  howpublished = {Afkondigingsblad van Aruba 2018 no. 68},
  year         = {2018}
}
```
