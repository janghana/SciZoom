import json
import os
import pandas as pd
import torch
from transformers import pipeline, AutoTokenizer
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

BASE = "${WORKSPACE_ROOT}/data/SciZoom"
FINAL_OUTPUTS = os.path.join(BASE, "SciZoom/scripts_llm/final_outputs")
DEEPSEEK_PATH = os.path.join(BASE, "outputs/deepseek_r1_outputs.jsonl")
OUTPUT_CSV = os.path.join(BASE, "outputs/nli_entailment_results.csv")

MODEL_FILES = {
    "Qwen2-7B": os.path.join(FINAL_OUTPUTS, "Qwen2-7B-Instruct.jsonl"),
    "Llama-3.1-8B": os.path.join(FINAL_OUTPUTS, "Llama-3.1-8B-Instruct.jsonl"),
    "Llama-3-8B": os.path.join(FINAL_OUTPUTS, "Meta-Llama-3-8B-Instruct.jsonl"),
    "Mistral-7B-v0.3": os.path.join(FINAL_OUTPUTS, "Mistral-7B-Instruct-v0.3.jsonl"),
    "Mistral-7B-v0.1": os.path.join(FINAL_OUTPUTS, "Mistral-7B-Instruct-v0.1.jsonl"),
    "Qwen-7B": os.path.join(FINAL_OUTPUTS, "Qwen-7B-Chat.jsonl"),
}

PAIRS = [
    ("Abs→TL;DR", "gen_abstract", "gen_tldr"),
    ("Abs→Contrib", "gen_abstract", "gen_contrib"),
    ("Contrib→TL;DR", "gen_contrib", "gen_tldr"),
]

def load_model_data(path, model_name):
    records = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if model_name == "DeepSeek-R1":
                if d.get("status") != "success":
                    continue
                try:
                    g = json.loads(d["generated"])
                except (json.JSONDecodeError, KeyError):
                    continue
                contrib = g.get("contributions", "")
                if isinstance(contrib, list):
                    contrib = " ".join(contrib)
                records.append({
                    "gen_abstract": g.get("abstract", ""),
                    "gen_contrib": contrib,
                    "gen_tldr": g.get("tldr", ""),
                })
            else:
                ga = d.get("gen_abstract", "")
                gc = d.get("gen_contrib", "")
                gt = d.get("gen_tldr", "")
                if ga and gc and gt:
                    records.append({"gen_abstract": ga, "gen_contrib": gc, "gen_tldr": gt})
    return records

def truncate_pair(premise, hypothesis, tokenizer, max_len=1024):
    p_tokens = tokenizer.encode(premise, add_special_tokens=False)
    h_tokens = tokenizer.encode(hypothesis, add_special_tokens=False)

    budget = max_len - 3
    if len(p_tokens) + len(h_tokens) > budget:

        p_budget = min(len(p_tokens), int(budget * 2 / 3))
        h_budget = budget - p_budget
        if len(h_tokens) > h_budget:
            h_tokens = h_tokens[:h_budget]
        if len(p_tokens) > p_budget:
            p_tokens = p_tokens[:p_budget]
        premise = tokenizer.decode(p_tokens, skip_special_tokens=True)
        hypothesis = tokenizer.decode(h_tokens, skip_special_tokens=True)
    return premise, hypothesis

def run_nli_for_model(records, nli_pipe, tokenizer, batch_size=128):
    results = {}
    for pair_name, premise_key, hyp_key in PAIRS:

        inputs = []
        for r in records:
            p, h = r[premise_key], r[hyp_key]
            if not p or not h:
                continue
            p, h = truncate_pair(p, h, tokenizer)
            inputs.append({"text": p, "text_pair": h})

        if not inputs:
            results[pair_name] = {"Entail%": 0, "Contradict%": 0, "Neutral%": 0, "n": 0}
            continue

        counts = {"ENTAILMENT": 0, "CONTRADICTION": 0, "NEUTRAL": 0}
        for i in tqdm(range(0, len(inputs), batch_size), desc=f"  {pair_name}", leave=False):
            batch = inputs[i:i+batch_size]
            preds = nli_pipe(
                [{"text": b["text"], "text_pair": b["text_pair"]} for b in batch],
                truncation=True, max_length=1024
            )
            for pred in preds:
                counts[pred["label"]] += 1

        total = sum(counts.values())
        results[pair_name] = {
            "Entail%": round(100 * counts["ENTAILMENT"] / total, 1),
            "Contradict%": round(100 * counts["CONTRADICTION"] / total, 1),
            "Neutral%": round(100 * counts["NEUTRAL"] / total, 1),
            "n": total,
        }
    return results

def main():
    print("Loading NLI model...")
    nli_pipe = pipeline(
        "text-classification",
        model="microsoft/deberta-large-mnli",
        device=0,
        batch_size=32,
    )
    tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-large-mnli")
    print("Model loaded.\n")

    all_models = dict(MODEL_FILES)
    all_models["DeepSeek-R1"] = DEEPSEEK_PATH

    all_results = []
    for model_name, path in all_models.items():
        print(f"Processing {model_name}...")
        records = load_model_data(path, model_name)
        print(f"  Loaded {len(records)} records")
        pair_results = run_nli_for_model(records, nli_pipe, tokenizer)
        for pair_name, metrics in pair_results.items():
            all_results.append({
                "Model": model_name,
                "Pair": pair_name,
                **metrics,
            })

        for pair_name, m in pair_results.items():
            print(f"  {pair_name}: E={m['Entail%']}% C={m['Contradict%']}% N={m['Neutral%']}% (n={m['n']})")
        print()

    df = pd.DataFrame(all_results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nResults saved to {OUTPUT_CSV}")

    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    pivot = df.pivot_table(index="Model", columns="Pair", values=["Entail%", "Contradict%", "Neutral%"])
    print(pivot.to_string())

if __name__ == "__main__":
    main()
