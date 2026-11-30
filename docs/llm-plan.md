# Plan: an Aruban Papiamento LLM

Written 2026-11-30. Nothing was trained and the GPU was not used. Items marked (est.) are my estimates, not measurements.

## Recommendation

Fine-tune an Apache-2.0 base in two tiers. First prove the recipe locally on **Qwen3.5-4B-Base**. Then, if the pilot works, train the final model on a rented GPU on **Gemma 4 12B** or **Qwen3.5-9B-Base**, whichever wins a one-hour zero-shot bake-off. Keep two weight lines: a **local-only model** trained on everything, and a **clean model** trained only on data you may release. Only the clean line keeps a commercial option.

## 1. Base models (checked on the HF API and cards, 2026-11-30)

Tokenizer cost (Granite 1.62, Apertus 1.54, NLLB 1.39; all about 1.5, so it does not decide the choice; 23M words is about 35M tokens) was measured locally: 5,000 random sentences (112k words) from `data/mono/pap_aw.txt`.

| Model | Params | Licence | Tokens/word on pap-AW | QLoRA on 8 GB |
|---|---|---|---|---|
| [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) | 4.7B | Apache-2.0 | 1.51 | Likely, tight with the GPU also in use (est.) |
| [Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) | 9.7B | Apache-2.0 | 1.51 (same tokenizer) | No; cloud |
| [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B) | 8.0B stored (4B effective) | Apache-2.0 | 1.48 | Doubtful: [Unsloth's guide](https://unsloth.ai/docs/models/gemma-4/train) says E4B needs 10 GB; E2B fits 8 GB |
| [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) | 12.0B | Apache-2.0 | 1.48 (same tokenizer) | No; cloud |
| [Ministral 3 8B Base](https://huggingface.co/mistralai/Ministral-3-8B-Base-2512) | 8.9B | Apache-2.0 | 1.54 | No (about 5.5 GB of weights in 4-bit plus activations is too tight) (est.) |



Papiamento evidence:
- Qwen3's blog [lists Papiamento](https://qwenlm.github.io/blog/qwen3/) among its 119 languages. The Qwen3.5 card claims [201 languages](https://huggingface.co/Qwen/Qwen3.5-9B), but I did not find a list naming Papiamento there.
- Gemma 4 claims "pre-trained on 140+ languages" ([card](https://huggingface.co/google/gemma-4-12B-it)). I found no list naming Papiamento.
- I found **no published LLM benchmark** on Papiamento. [LengaGPT](https://www.curacaochronicle.com/post/local/lengagpt-a-new-ai-language-model-for-papiamentu) (Curaçao, Feb 2025) is a press release with no base model and no metrics. So zero-shot ability is unknown and must be measured (see section 3).

Excluded: Llama (Llama licence, not Apache). [Tiny Aya](https://huggingface.co/CohereLabs/tiny-aya-global) is CC-BY-NC-4.0, which repeats the NLLB problem.

## 2. Recipe

**Stage A, continued pretraining (CPT) with LoRA/QLoRA, rank 64, on all linear layers plus embeddings left frozen.**
- Data: `pap_aw.txt` (Aruban only). Take `pap_cw` only as a labelled Curaçao class for stage B, never as plain text.
- Prefix each document with a source and orthography tag (`<aw>`), so the model can be steered.
- 1 epoch, about 35M tokens. A LoRA CPT teaches style and vocabulary; it will not add much knowledge, which is why facts come from RAG.

**Stage B, supervised fine-tuning (SFT), about 40–60k examples, as chat turns with a system prompt.**

| Task | Source | Size | Who makes it |
|---|---|---|---|
| Translation pap↔eng↔nld, six directions | 7k clean pairs, plus about 30k of the 200k mined pairs after the existing scoring filter; targets run through `nmt/education.py` | 25k | Code. Nld targets come from `gobierno_pap_nl`. |
| Same, Claude-written Aruban pairs | `data/claude_pairs/` | all | Claude (in progress) |
| Translate the 210 training prompts (eng/spa) | `prompts.jsonl` minus the 45 eval rows; CC0 | 210 × 3 | Claude, then native check |
| Spelling correction | Take Aruban sentences, corrupt them with the 372 reverse variants, the 42 barbarismos, and Curaçao rules; target is the original | 10k | Code. The converter is the oracle. |
| Spelling explanation | Same, plus the rule id and message from `rules.jsonl` | 3k | Code and Claude |
| Grammar Q&A | 192 `grammar` rules and 49 `rules` (each has match, no_match and fix tests) | 2–3k | Claude paraphrases; tests give right and wrong examples |
| Aruban vs Curaçao | `pap_cw` and `pap_aw` sentences: "which standard?" and "rewrite in Aruban" | 5k | Code |
| RAG answers with citations `[1]` | Real top-5 passages from `nmt/search_index.py` for generated questions; answer only from the passages | 5k | Claude |
| RAG refusals ("not in the sources") | Same, with the right passage removed | 1k | Code |
| Chat and general help | Claude-written Aruban dialogues; plus a small general English/Dutch instruction replay | 3k + 5k | Claude |

Notes on the ARUBAGOV33 data ([README](../data/raw/arubagov33/README.md)):
- Every row is `draft`; none is reviewed, and most translations are machine drafts. Treat its grammar and rules as a good source of structure, not as ground truth. Have a native speaker review a sample of 100 before a release.
- `eval_prompts.jsonl` (45 rows) has English or Spanish sources and **no Papiamento references**. Use it only for reference-free scoring (lexicon rate, rule-checker pass rate, judge). Never train on it.
- Licence is CC BY 4.0, so the clean line can use it with attribution. `prompts` and `eval_prompts` are CC0.

**Stage C, preference tuning (DPO or ORPO).** Pairs come from three places:
1. Automatic: sample two answers; the one with a higher lexicon rate, fewer rule hits and fewer barbarismos wins.
2. Curaçao-spelled output is "rejected", the converted version "chosen".
3. App feedback (thumbs and corrections): build the log first; expect under 1k pairs early.

## 3. Evaluation (fixed suite, frozen before training)

1. **Lexicon rate** (`nmt/aruban_rate.py`) on all free-text outputs.
2. **Rule pass rate:** run the 49 regex rules from `rules.jsonl` over the output; report hits per 100 words.
3. **ARUBAGOV33 `eval_prompts`:** translate the 45 into Papiamento; score with 1 and 2, plus a blind native-speaker rating.
4. **FLORES+** (`pap_Latn`, [CC-BY-SA](https://huggingface.co/datasets/openlanguagedata/flores_plus)) with chrF++ in six directions. The Papiamento reference may be in the Curaçao standard, so report chrF twice: raw, and with the reference passed through the converter. Compare with NLLB 600M and the fine-tuned NLLB, which already exist.
5. **Spelling detection:** 500 held-out sentences (half clean, half corrupted); report precision and recall of flagged words and exact-match of corrections. Add 100 hand-written real mistakes.
6. **Held-out QA:** 150 government and culture questions with the gold passage, made from documents held out by date and source (news repeats, so split by document, not by sentence). Report answer correctness, citation accuracy (does the cited passage support the claim) and refusal rate on unanswerable items.

"Correct Aruban" has no single metric. Use 1, 2 and 5 as automatic gates, and a **blind native review of 100 outputs** per release as the final decision. An LLM judge (Claude) is allowed for screening only. Judge it first against the native ratings before trusting it.

## 4. Compute and time (est.; verify with a 100-step run)

| Stage | Local 4070 8 GB, Qwen3.5-4B QLoRA | Cloud |
|---|---|---|
| CPT, 35M tokens | about 4–6 h at 1.5–2.5k tok/s | 9B or 12B on one A100 80 GB, about 3–5 h, **$5–10** |
| SFT, 50k examples (about 12M tokens) | about 1.5–2 h | about 1 h, **$2–4** |
| DPO, 5k pairs | about 1 h | under 1 h, **$2** |
| Eval suite | about 30 min | not needed |

Cloud prices: [RunPod](https://www.runpod.io/pricing) pages disagree. A100 is about $1.4–2.2/h, RTX 4090 about $0.7–0.9/h, H100 about $2.7–4.4/h. A full cloud run including three failed attempts is about **$40–80**. Cloud is justified for the 9B/12B final model only, because it does not fit 8 GB. Note the GPU already holds 2.3 GB for another job, which leaves under 6 GB for QLoRA.

## 5. Licensing and the commercial option

- Base: Apache-2.0 (Qwen3.5, Gemma 4, Ministral 3) allows commercial use. Gemma 4 moved to Apache-2.0; Gemma 3 used the custom Gemma licence, so do not use Gemma 3.
- The existing audit in `hf/LICENSES.md` already flags a local news site and gobierno.aw as copyrighted. If a **public or commercial** model is trained on them, the weights carry that risk. Keep them in the local-only line, or ask the publisher and BUVO in writing.
- The clean line uses: ARUBAGOV33 (CC BY 4.0, CC0), your own pairs once you confirm ownership, Tatoeba, translatewiki, law texts, and Claude-written data.
- **Check Anthropic's terms before training on Claude outputs.** The commercial terms restrict using outputs to build competing AI models. I did not verify the current wording; confirm that a Papiamento assistant is in scope. This is the biggest open licence question, and it is bigger than the base-model choice.

## 6. First milestone (about one day)

1. (1 h) Freeze the eval suite and write `nmt/llm_eval.py`; build the held-out QA from documents split by date.
2. (1 h, when the GPU is free) Zero-shot baseline of Qwen3.5-4B, Gemma 4 E4B (or E2B if it does not fit) and Ministral 3 8B in 4-bit.
3. (3 h) Build 8–10k SFT examples from code only: translation, spelling correction, Aruban/Curaçao discrimination, grammar tests. No Claude data is needed yet.
4. (2 h) QLoRA SFT on the best 4B model (skip CPT for now); measure peak VRAM and tokens/s, which also gives the real numbers for section 4.
5. (1 h) Run the suite and compare with the zero-shot baseline and NLLB. A pass is: lexicon rate and spelling F1 clearly above baseline, and no loss on English/Dutch.
6. Decide on CPT and the cloud run from the result. Near-NLLB zero-shot scores mean CPT matters less.

## Risks and unknowns

- Papiamento zero-shot ability of the Qwen3.5 and Gemma 4 pretraining is unverified; the baseline in step 2 settles it.
- 8 GB QLoRA fit for Qwen3.5-4B is unmeasured. Gemma 4 E4B likely does not fit.
- ARUBAGOV33 is entirely unreviewed draft data; errors in it would be copied into the model.
- Claude-generated text can drift to Curaçao spelling or Spanish; run every row through the converter and barbarismos check.
