import csv, json, os

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct"

RETRY_PUBLISHED = ("3 attempts; temperature 0.1/0.2/0.3; max_tokens 2048/2560/3072; "
                   "input budget SHRINKS 10,000 -> 8,000 -> 6,000 chars, minus 2,000 "
                   "more if the previous attempt hit the token cap")
RETRY_FIXED = ("3 attempts; temperature 0.1/0.2/0.3; max_tokens 2048/2560/3072; "
               "input budget FIXED across attempts")
GREEDY = "none; greedy, single pass"

ROWS = [
 dict(name="published", csv_condition="(per_sample_merged.csv, no condition column)",
      system="6 zero-shot systems",
      input="front-back smart_truncate, 10,000 chars at attempt 1",
      template=("published string templates; TEMPLATE_LLAMA carries the malformed "
                "`<|start_header_id|>system<|end_header_id|}`; Qwen2-7B also receives "
                "TEMPLATE_LLAMA"),
      json_forced="no", retry=RETRY_PUBLISHED,
      population=("full corpus 44,946; the published tables score 29,240-44,939 per "
                  "system; test subset 2,937-4,493 of 4,495"),
      source="SciZoom/scripts_llm/run_benchmark.py"),
 dict(name="T0", csv_condition="T0", system="6 zero-shot systems",
      input="front-back smart_truncate, 10,000 chars",
      template="published string templates, unchanged", json_forced="no",
      retry=RETRY_FIXED, population="test 4,495",
      source="v1/code/wp8_generate.py"),
 dict(name="T0-fix", csv_condition="T0_fixed (file suffix _T0_fixed)",
      system="Llama-3-8B, Llama-3.1-8B",
      input="front-back smart_truncate, 10,000 chars",
      template="published Llama template with `<|end_header_id|}` repaired to `>`",
      json_forced="no", retry=RETRY_FIXED, population="test 4,495",
      source="v2/code/v2_generate.py --fix-llama-template"),
 dict(name="R3b", csv_condition="R3b_chat", system="6 zero-shot systems",
      input="front-back smart_truncate, 10,000 chars",
      template=("each model's own tokenizer.apply_chat_template, system + user roles, "
                "same text; Qwen-7B-Chat has no chat_template so it keeps the model "
                "repo's official ChatML format, which equals the published template"),
      json_forced="no", retry=RETRY_FIXED, population="test 4,495",
      source="WORK/code/r3_generate.py --prompt-mode chat"),
 dict(name="R3c", csv_condition="R3c_json", system="6 zero-shot systems",
      input="front-back smart_truncate, 10,000 chars",
      template="same as R3b",
      json_forced=("yes, vLLM StructuredOutputsParams with the JSON schema the existing "
                   "parser expects; stop strings are dropped because the schema "
                   "terminates the object"),
      retry=RETRY_FIXED, population="test 4,495",
      source="WORK/code/r3_generate.py --prompt-mode chat --json-schema"),
 dict(name="LED-16k", csv_condition="LED_16384",
      system="LED-base-16384, trained on this input",
      input="front-back to 16,384 LED tokens",
      template="n/a, sequence-to-sequence", json_forced="n/a", retry=GREEDY,
      population="test 4,495 (TL;DR 2,140)",
      source="v1/code/wp10_finetune.py, *_mixed checkpoints"),
 dict(name="R4a", csv_condition="LED_chars10k_inf",
      system="the LED-16k checkpoints, inference only",
      input="front-back smart_truncate, 10,000 chars",
      template="n/a", json_forced="n/a", retry=GREEDY,
      population="test 4,495 (TL;DR 2,140)",
      source="WORK/code/r4_led_infer.py --input-mode chars10k"),
 dict(name="R4b", csv_condition="LED_chars10k_tr",
      system="LED-base-16384 trained from scratch on this input",
      input="front-back smart_truncate, 10,000 chars, for train, val and test",
      template="n/a", json_forced="n/a", retry=GREEDY,
      population="test 4,495 (TL;DR 2,140)",
      source="WORK/code/r4b_led_train.py --input-mode chars10k"),
 dict(name="R4c", csv_condition="R4c_led_input",
      system="zero-shot systems whose native window fits the input",
      input=("the text LED actually saw: front-back to 16,382 LED tokens, decoded; "
             "max_model_len 32,768 with 2,048 reserved for output"),
      template="same as R3b", json_forced="no", retry=RETRY_FIXED,
      population=("test 4,495 for Mistral-v0.1, Mistral-v0.3, Llama-3.1-8B, Qwen2-7B; "
                  "0 papers for Llama-3-8B and Qwen-7B-Chat, whose native window is "
                  "8,192 tokens"),
      source="WORK/code/r3_generate.py --input-mode led_text --skip-if-too-long"),
 dict(name="R4cJ", csv_condition="R4cJ_led_input_json",
      system="same as R4c", input="same as R4c", template="same as R3b",
      json_forced="yes, same schema as R3c", retry=RETRY_FIXED,
      population="same as R4c",
      source="WORK/code/r3_generate.py --input-mode led_text --json-schema"),
 dict(name="R10-i", csv_condition="i_published_input", system="Qwen3.5-27B",
      input="front-back smart_truncate, 10,000 chars",
      template=("tokenizer.apply_chat_template with enable_thinking=False; "
                "max_model_len 32,768"),
      json_forced="no", retry=RETRY_FIXED, population="test 4,495",
      source="WORK/code/r3_generate.py --no-thinking --input-mode front_back_chars"),
 dict(name="R10-ii", csv_condition="ii_abstract_only", system="Qwen3.5-27B",
      input="the abstract alone",
      template="same as R10-i", json_forced="no", retry=RETRY_FIXED,
      population="test 4,495; the Abstract output is generated but not scored",
      source="WORK/code/r3_generate.py --input-mode abstract_only"),
 dict(name="R10-iii", csv_condition="iii_body", system="Qwen3.5-27B",
      input=("the paper body = full_text, which clean_text.py has already stripped of "
             "the abstract; GROBID was unavailable (D4); head-truncated to 30,720 "
             "tokens"),
      template="same as R10-i", json_forced="no", retry=RETRY_FIXED,
      population="test 4,495",
      source="WORK/code/r3_generate.py --input-mode body"),
 dict(name="R10-iv", csv_condition="iv_body_masked", system="Qwen3.5-27B",
      input="the R10-iii body with the Stage-1 contribution span removed",
      template="same as R10-i", json_forced="no", retry=RETRY_FIXED,
      population="author-written test papers, 1,222",
      source="WORK/code/r3_generate.py --input-mode body_masked"),
 dict(name="R5-arm1", csv_condition="mask_mode=document",
      system="Qwen3-4B-Instruct-2507, the published Stage-3 generator",
      input=("abstract + the last intro paragraph re-extracted from the whole paper "
             "after mask_contrib_span was applied to it; 2,048-token input cap"),
      template="tokenizer.apply_chat_template, user role only, as Stage 3 ran it",
      json_forced="no",
      retry="none; greedy, do_sample=False, 256 new tokens",
      population="12,602 author-written papers",
      source="WORK/code/r5_generate.py --mask-mode document"),
 dict(name="R5-arm2", csv_condition="mask_mode=intro",
      system="same as R5-arm1",
      input=("abstract + the stored intro_last_para with mask_contrib_span applied to "
             "that string only, which keeps the published Stage-3 input construction"),
      template="same as R5-arm1", json_forced="no",
      retry="none; greedy, do_sample=False, 256 new tokens",
      population="12,602 author-written papers",
      source="WORK/code/r5_generate.py --mask-mode intro"),
 dict(name="R5-27B", csv_condition="mask_mode=intro, model=Qwen3.5-27B",
      system="Qwen3.5-27B",
      input="identical to R5-arm2", template="same prompt, enable_thinking=False",
      json_forced="no", retry="none; greedy, 256 new tokens",
      population="author-written test papers, 1,222",
      source="WORK/code/r5_generate.py --mask-mode intro --model Qwen/Qwen3.5-27B"),
]

COLS = ["name", "csv_condition", "system", "input", "template", "json_forced",
        "retry", "population", "source"]

def main():
    os.makedirs(f"{OUT}/R0_inventory", exist_ok=True)
    with open(f"{OUT}/R0_inventory/conditions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(ROWS)
    md = ["# 1a — condition definitions", "",
          "Every result table in `REBUTTAL_FACTS.md` uses the **name** in the first",
          "column. `csv_condition` is the string that appears in the per-sample CSVs.",
          "Nothing here is taken from the paper; the values are read out of the run",
          "configs and the generation scripts named in the last column.", ""]
    for r in ROWS:
        md.append(f"## {r['name']}")
        md.append("")
        md.append(f"| field | value |")
        md.append(f"|---|---|")
        for c in COLS[1:]:
            md.append(f"| {c} | {r[c]} |")
        md.append("")
    open(f"{OUT}/R0_inventory/CONDITIONS.md", "w").write("\n".join(md))
    print(f"[write] {len(ROWS)} conditions -> {OUT}/R0_inventory/conditions.csv "
          f"and CONDITIONS.md")

if __name__ == "__main__":
    main()
