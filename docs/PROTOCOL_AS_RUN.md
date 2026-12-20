# PROTOCOL_AS_RUN

What was actually executed, read out of the code rather than from the paper. Facts only.
Extracted by `v2/code/a4_*` into `A4_protocol/legacy_run_facts.json`; every value below is
quoted from a source file and the file:line is given.

---

## 1. Legacy benchmark run (the published numbers)

Script: `SciZoom/scripts_llm/run_benchmark.py`
Input: `../scizoom_text_clean.jsonl` (the full 44,946-paper corpus, no split)
Output: `benchmark_results_smart_v4/<model>_part_<worker>.jsonl`, later merged into
`scripts_llm/final_outputs/<model>.jsonl`

### Engine

| setting | value |
|---|---|
| `tensor_parallel_size` | 1 |
| `gpu_memory_utilization` | 0.70 |
| `max_model_len` | **8192** — the same for all six models |
| `enforce_eager` | False |
| `enable_chunked_prefill` | True |
| mini-batch | 10 papers |

### One prompt produces all three targets

There is no per-task prompt and no 512/512/64 budget. A single prompt asks for a JSON
object with `abstract`, `contributions` and `tldr`, and `2048` tokens are
allotted to the whole object.

### Input construction

`smart_truncate(text, max_chars)` keeps the first and last `max_chars/2` characters and
splices them with the literal string `\n\n... [Content omitted] ...\n\n`.

- The function's **default** is `max_chars=12000`, but that default is
  never used: the call site always passes `base_max`.
- Attempt 1 passes **10000 characters**.
- On retry the budget *shrinks*: `10000 - 2000*(attempt-1) chars`.
- If the previous attempt hit the token cap, it shrinks further: `max(4000, base_max-2000)`.

So the input length is a function of the retry count, and the published per-sample scores
are **not** from a single fixed input scheme. This is why v1 re-ran T0 rather than reusing
the published outputs, and reports the published ones separately as `T0_legacy`.

### Decoding and retries

| attempt | temperature | `max_tokens` | input budget |
|---|---|---|---|
| 1 | 0.1 | 2048 | 10,000 chars |
| 2 | 0.2 | 2560 | 8,000 chars (6,000 if attempt 1 hit the cap) |
| 3 | 0.3 | 3072 | 6,000 chars (4,000 if a previous attempt hit the cap) |

Formula in code: temperature `0.1 + 0.1*(attempt-1)`, max_tokens `2048 + 512*(attempt-1)`,
up to `MAX_RETRIES=3` attempts. **Decoding is not greedy.**
Stop strings: "<|eot_id|>", "<end_of_turn>", "</s>", "```".

### Validity test

`is_valid(data)` requires all of 'abstract', 'contributions', 'tldr' to be present and truthy,
and `contributions` to be a `list`. A record that never satisfies this after 3 attempts is
written with `status: "failed"` and **excluded from the published tables**, which is why
per-model *n* ranges from 29,240 to 44,939.

`extract_json` first tries `text[text.find('{'):text.rfind('}')+1]`; if no closing brace
is found it appends `'"],"tldr":"(truncated)"}'` when a `"contributions"` array is open,
otherwise a bare `}`, and retries the parse.

### Prompt templates, verbatim

Selection logic in `get_prompt`: `"gemma"` → GEMMA, `"mistral"` → MISTRAL,
`"llama-2"` → LLAMA2, `"qwen-7b"` and not `"qwen2"` → QWEN1, **otherwise → LLAMA**.
So Llama-3, Llama-3.1 *and* Qwen2-7B all receive `TEMPLATE_LLAMA`.

#### TEMPLATE_LLAMA — used for Meta-Llama-3-8B, Llama-3.1-8B and Qwen2-7B

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|}

You are a helpful AI assistant for academic summarization.
Your task is to draft a structured abstract from the provided paper text.
Constraints: Return ONLY a valid JSON object.

<|eot_id|><|start_header_id|>user<|end_header_id|>

[Full Paper Text]
{full_text}

Response (JSON) format:
{
    "abstract": "Drafted abstract text.",
    "contributions": ["Contribution 1", "Contribution 2", "Contribution 3"],
    "tldr": "One sentence summary."
}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

**This template contains a malformed special token**: the system header closes with
`<|end_header_id|}` (a right brace) instead of `<|end_header_id|>`. B2 re-runs the two
Llama models with the brace corrected and reports the difference.

#### TEMPLATE_MISTRAL — used for Mistral-7B-Instruct v0.1 and v0.3

```
<s>[INST] You are a helpful AI assistant.
Draft a structured abstract (JSON) from the text below.

[Full Paper Text]
{full_text}

Response (JSON) format:
{
    "abstract": "Drafted abstract text.",
    "contributions": ["Contribution 1", "Contribution 2", "Contribution 3"],
    "tldr": "One sentence summary."
} [/INST]
```

#### TEMPLATE_QWEN1 — used for Qwen-7B-Chat only

```
<|im_start|>system
You are a helpful AI assistant for academic summarization.
Your task is to draft a structured abstract from the provided paper text.
Constraints: Return ONLY a valid JSON object.<|im_end|>
<|im_start|>user
[Full Paper Text]
{full_text}

Response (JSON) format:
{
    "abstract": "Drafted abstract text.",
    "contributions": ["Contribution 1", "Contribution 2", "Contribution 3"],
    "tldr": "One sentence summary."
}<|im_end|>
<|im_start|>assistant

```

Note that `TEMPLATE_QWEN1` and `TEMPLATE_LLAMA` embed the JSON skeleton with single
braces and are filled with `.replace("{full_text}", text)`, not `.format()`, so the
braces survive into the prompt as intended.

---

## 2. WP8 conditions T0–T4 (v1) and T5 (v2)

Script: `v1/code/wp8_generate.py` (v2 adds T5 and `--fix-llama-template` in
`v2/code/v2_generate.py`). Population: the 4,495-paper test split.

Prompts, the temperature/max_tokens retry schedule, the stop strings, `extract_json` and
`is_valid` are **copied verbatim** from `run_benchmark.py`. One deliberate change: the
input budget is held **fixed across retries**, because a scheme whose input length depends
on the retry count cannot be used to measure the effect of input construction.

| condition | input construction | budget | splice points | `max_model_len` |
|---|---|---|---|---|
| T0 | front-back | 10,000 chars | 1 | 8,192 |
| T1 | head only | 10,000 chars | 0 | 8,192 |
| T2 | head / middle / tail thirds | 10,000 chars | 2 | 8,192 |
| T3 | front-back, token budget | 5,000 tokens | 1 | 8,192 |
| T4 | front-back, token budget | 29,000 tokens | 1 | 32,768 |
| **T5** (v2) | **head only** | **5,000 chars** | **0** | 8,192 |

T3/T4 measure the budget in tokens with each model's own tokenizer, because "the smallest
context all six support" and "each model's native context" are only meaningful in tokens.
T4 is not run for Meta-Llama-3-8B (`max_position_embeddings` 8,192) or Qwen-7B-Chat
(`seq_length` 8,192), whose native window equals T3's.

---

## 3. full_text preprocessing

Script: `SciZoom/scripts/clean_text.py`.

The only transformation is removal of the abstract section, located by fuzzy-matching the
metadata abstract against the parsed text (`find_abstract_in_text`,
`remove_abstract_section`, `window_size=500`). The outcome is recorded per paper in
`_cleaning_method` and `_chars_removed`.

There is **no reference-stripping and no appendix-stripping step**, so `full_text` retains
the bibliography and any appendices. The original PDFs are not kept in the tree; only
`pdf_url` survives.

---

## 4. Contribution target pipeline

Script: `SciZoom/pre_analysis/extract_contributions_3stage.py`
(and `extract_iclr2023_contributions.py` for ICLR 2023).

| stage | what | output |
|---|---|---|
| 1 | regex search for a contribution list in the intro | `stage1_rulebased.jsonl` (`rule_contribs`, `context_before`, `intro_last_para`) |
| 2 | LLM validates the Stage-1 span | `stage2_validated.jsonl` (`stage2_validated`, `stage2_response`) |
| 3 | LLM writes contributions when Stage 2 rejects the span | `stage3_generated.jsonl` |

- Stage-3 generator: **`Qwen/Qwen3-4B-Instruct-2507`**.
- Stage-3 input: `abstract` + `intro_last_para[:1200]`, nothing else — **not** the full text.
- Stage-3 decoding: `do_sample=False` (greedy), `max_new_tokens=256`, the model's own chat
  template, input truncated at 2,048 tokens.
- Stage-3 prompt, verbatim:

```
Abstract: {abstract}

Introduction (last paragraph): {intro_last[:1200]}

Extract 2-5 key research contributions. Output as JSON array:
["contribution 1", "contribution 2", ...]
```

- Parser `parse_contributions_json` takes the first `\[.+?\]` match as JSON and keeps
  string items longer than 20 characters; otherwise it falls back to line splitting.

---

## 5. Model identifiers

| short name | HuggingFace repo | native context |
|---|---|---|
| Mistral-7B v0.1 | `mistralai/Mistral-7B-Instruct-v0.1` | 32,768 (`sliding_window` 4,096) |
| Mistral-7B v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` | 32,768 |
| Llama-3-8B | `meta-llama/Meta-Llama-3-8B-Instruct` | 8,192 |
| Llama-3.1-8B | `meta-llama/Llama-3.1-8B-Instruct` | 131,072 |
| Qwen-7B-Chat | `Qwen/Qwen-7B-Chat` | **8,192** (`seq_length`; `max_position_embeddings` says 32,768) |
| Qwen2-7B | `Qwen/Qwen2-7B-Instruct` | 32,768 |
| target generator | `Qwen/Qwen3-4B-Instruct-2507` | — |
| DeepSeek reference | `deepseek-ai/DeepSeek-R1`, run locally via vLLM | — |
| fine-tuned baseline | `allenai/led-base-16384` | 16,384 |

---

## 6. Metrics

Implementation: `scripts_llm/merge_outputs_v2.py`, copied verbatim into
`v1/code/metrics.py`.

| metric | exact call |
|---|---|
| ROUGE | `rouge_score.RougeScorer(['rouge1','rouge2','rougeL'], use_stemmer=True)`, F-measure. **`rougeL`, not `rougeLsum`** |
| BLEU | `nltk.translate.bleu_score.sentence_bleu`, `SmoothingFunction().method1`, lowercased whitespace tokens, one reference |
| METEOR | `nltk.translate.meteor_score.meteor_score`, lowercased whitespace tokens |
| BERTScore | `bert_score.score(..., lang="en")` → roberta-large, F1 |

List-valued references (`contributions`) are flattened by `to_string` with
`' '.join(str(x) for x in val)`, so the Contribution score is against one space-joined
string rather than per item.

---

## 7. Linguistic analysis — two different configurations in one paper

See `A3_lexicon_discrepancy/`. The paper contains two incompatible analyses:

| | lexicon | denominator | hedging Pre → Post |
|---|---|---|---|
| per-venue tables | `outputs/task3_4_linguistic.py`, 36 hedging / 30 assertive terms | `abstract.split()` | 3.269 → 2.519 (−22.9%) |
| paper body text | `post_analysis/scizoom_advanced_analysis_v{2,3}.ipynb`, 18 hedging / 20 assertive terms | `nltk.word_tokenize` | **1.88 → 1.45** |

Both were reproduced exactly. The analysed text (the abstract, skipping abstracts under
50 characters) is the same in both.
