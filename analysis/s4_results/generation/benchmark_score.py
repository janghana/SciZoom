import json
import glob
import os
import csv
from collections import defaultdict
from tqdm import tqdm

import nltk
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

MODEL_SOURCE_MAP = {
    "benchmark_results_smart_v3": [
        "Llama-2-7b-chat-hf",
    ],
}

SOURCE_FILE = "../scizoom_text_clean.jsonl"
OUTPUT_DIR = "final_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def is_pre_llm(venue: str, year: int) -> bool:
    venue_lower = venue.lower() if venue else ""
    if "iclr" in venue_lower and year in [2020, 2021, 2022, 2023]:
        return True
    if "neurips" in venue_lower and year in [2021, 2022]:
        return True
    return False

def get_model_name(filename):
    base = os.path.basename(filename)
    if "_part_" in base:
        return base.split("_part_")[0]
    return "Unknown"

def to_string(val):
    if val is None:
        return ''
    if isinstance(val, dict):
        return str(val.get('text', '')) if 'text' in val else str(val)
    if isinstance(val, list):
        return ' '.join(str(x) for x in val)
    return str(val) if val else ''

def load_source_data(filepath):
    print(f"Loading source data from {filepath}...")
    data = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading source"):
            try:
                row = json.loads(line)
                pid = row.get('id')
                if pid:
                    data[pid] = row
            except:
                pass
    print(f"Loaded {len(data):,} papers")
    return data

def load_model_results_multi(model_source_map):
    print("Loading model results from multiple directories...")
    model_data = defaultdict(dict)

    for input_dir, model_list in model_source_map.items():
        if not os.path.exists(input_dir):
            print(f"  [WARN] Directory not found: {input_dir}")
            continue

        result_files = glob.glob(os.path.join(input_dir, "*.jsonl"))

        for fpath in result_files:
            model_name = get_model_name(fpath)

            if model_name not in model_list:
                continue

            with open(fpath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        pid = row.get('id')
                        status = row.get('status', 'unknown')

                        if pid:
                            current = model_data[model_name].get(pid, {}).get('status')
                            if current != 'success':
                                model_data[model_name][pid] = row
                    except:
                        pass

    for model_name in sorted(model_data.keys()):
        total = len(model_data[model_name])
        success = sum(1 for r in model_data[model_name].values() if r.get('status') == 'success')
        print(f"  {model_name}: {success:,} success / {total:,} total")

    return model_data

def extract_generated_fields(generated_text):
    try:
        s = generated_text.find('{')
        e = generated_text.rfind('}') + 1
        if s == -1 or e == 0:
            return None, None, None
        data = json.loads(generated_text[s:e])
        abstract = data.get('abstract', '')
        contributions = data.get('contributions', [])
        if isinstance(contributions, list):
            contributions = ' '.join(str(c) for c in contributions)
        tldr = data.get('tldr', '')
        return abstract, contributions, tldr
    except:
        return None, None, None

def compute_rouge(pred, ref):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    if not pred or not ref:
        return {'rouge1': 0, 'rouge2': 0, 'rougeL': 0}
    pred = to_string(pred)
    ref = to_string(ref)
    scores = scorer.score(ref, pred)
    return {
        'rouge1': scores['rouge1'].fmeasure,
        'rouge2': scores['rouge2'].fmeasure,
        'rougeL': scores['rougeL'].fmeasure
    }

def compute_bertscore_batch(preds, refs, batch_size=64):
    from bert_score import score as bert_score
    if not preds or not refs:
        return []

    preds = [to_string(p) for p in preds]
    refs = [to_string(r) for r in refs]

    valid_pairs = [(p, r) for p, r in zip(preds, refs) if p and r]
    if not valid_pairs:
        return []

    preds = [p for p, r in valid_pairs]
    refs = [r for p, r in valid_pairs]

    all_f1 = []
    for i in tqdm(range(0, len(preds), batch_size), desc="BERTScore batches"):
        batch_preds = preds[i:i+batch_size]
        batch_refs = refs[i:i+batch_size]
        P, R, F1 = bert_score(batch_preds, batch_refs, lang="en", verbose=False, device="cuda:0")
        all_f1.extend(F1.tolist())
    return all_f1

def compute_bleu(pred, ref):
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    if not pred or not ref:
        return 0
    pred = to_string(pred)
    ref = to_string(ref)
    if not pred or not ref:
        return 0
    pred_tokens = pred.lower().split()
    ref_tokens = [ref.lower().split()]
    smoothie = SmoothingFunction().method1
    try:
        return sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothie)
    except:
        return 0

def compute_meteor(pred, ref):
    from nltk.translate.meteor_score import meteor_score
    if not pred or not ref:
        return 0
    pred = to_string(pred)
    ref = to_string(ref)
    if not pred or not ref:
        return 0
    try:
        return meteor_score([ref.lower().split()], pred.lower().split())
    except:
        return 0

def avg_scores(scores_list):
    if not scores_list:
        return {'rouge1': 0, 'rouge2': 0, 'rougeL': 0, 'bleu': 0, 'meteor': 0, 'bertscore': 0}
    return {
        'rouge1': sum(s.get('rouge1', 0) for s in scores_list) / len(scores_list),
        'rouge2': sum(s.get('rouge2', 0) for s in scores_list) / len(scores_list),
        'rougeL': sum(s.get('rougeL', 0) for s in scores_list) / len(scores_list),
        'bleu': sum(s.get('bleu', 0) for s in scores_list) / len(scores_list),
        'meteor': sum(s.get('meteor', 0) for s in scores_list) / len(scores_list),
        'bertscore': sum(s.get('bertscore', 0) for s in scores_list) / len(scores_list),
    }

def print_latex_main_table(all_scores, model_order):
    print("\n% ============================================================")
    print("% Table: Main Results (replaces Tab 5 in paper)")
    print("% ============================================================")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Zero-shot performance on \scizoom benchmark. All metrics reported as percentages.}")
    print(r"\label{tab:main_results}")
    print(r"\resizebox{\linewidth}{!}{%")
    print(r"\begin{tabular}{ll|cccccc}")
    print(r"\toprule")
    print(r"\textbf{Task} & \textbf{Model} & R-1 & R-2 & R-L & BLEU & MTR & BS \\")
    print(r"\midrule")

    for task, task_label in [('abstract', 'Abstract'), ('contrib', 'Contrib'), ('tldr', 'TL;DR')]:
        for i, model_name in enumerate(model_order):
            if model_name not in all_scores:
                continue
            s = all_scores[model_name][task]['all']
            n = all_scores[model_name][task]['n_pre'] + all_scores[model_name][task]['n_post']
            short = model_name.replace("-Instruct", "").replace("Meta-", "").replace("-v0.3", "-v0.3").replace("-v0.1", "-v0.1")

            prefix = r"\multirow{" + str(len([m for m in model_order if m in all_scores])) + r"}{*}{" + task_label + "}" if i == 0 else ""

            print(f"{prefix} & {short} & "
                  f"{s['rouge1']*100:.1f} & {s['rouge2']*100:.1f} & {s['rougeL']*100:.1f} & "
                  f"{s['bleu']*100:.1f} & {s['meteor']*100:.1f} & {s['bertscore']*100:.1f} \\\\")

        if task != 'tldr':
            print(r"\midrule")

    print(r"\bottomrule")
    print(r"\end{tabular}}")
    print(r"\end{table}")

def print_latex_era_table(all_scores, model_order):
    print("\n% ============================================================")
    print("% Table: Cross-Era Results (NEW table for paper)")
    print("% ============================================================")
    print(r"\begin{table*}[t]")
    print(r"\centering")
    print(r"\caption{Cross-era evaluation on \scizoom. Performance comparison between \prellm and \postllm test sets. $n$ denotes the number of evaluated papers.}")
    print(r"\label{tab:cross_era_full}")
    print(r"\resizebox{\textwidth}{!}{%")
    print(r"\begin{tabular}{l|l|rcccccc|rcccccc}")
    print(r"\toprule")
    print(r"& & \multicolumn{7}{c|}{\textbf{\prellm}} & \multicolumn{7}{c}{\textbf{\postllm}} \\")
    print(r"\textbf{Task} & \textbf{Model} & $n$ & R-1 & R-2 & R-L & BLEU & MTR & BS & $n$ & R-1 & R-2 & R-L & BLEU & MTR & BS \\")
    print(r"\midrule")

    for task, task_label in [('abstract', 'Abstract'), ('contrib', 'Contrib'), ('tldr', 'TL;DR')]:
        valid_models = [m for m in model_order if m in all_scores]
        for i, model_name in enumerate(valid_models):
            s_pre = all_scores[model_name][task]['pre']
            s_post = all_scores[model_name][task]['post']
            n_pre = all_scores[model_name][task]['n_pre']
            n_post = all_scores[model_name][task]['n_post']
            short = model_name.replace("-Instruct", "").replace("Meta-", "").replace("-v0.3", "-v0.3").replace("-v0.1", "-v0.1")

            prefix = r"\multirow{" + str(len(valid_models)) + r"}{*}{" + task_label + "}" if i == 0 else ""

            print(f"{prefix} & {short} & "
                  f"{n_pre:,} & {s_pre['rouge1']*100:.1f} & {s_pre['rouge2']*100:.1f} & {s_pre['rougeL']*100:.1f} & "
                  f"{s_pre['bleu']*100:.1f} & {s_pre['meteor']*100:.1f} & {s_pre['bertscore']*100:.1f} & "
                  f"{n_post:,} & {s_post['rouge1']*100:.1f} & {s_post['rouge2']*100:.1f} & {s_post['rougeL']*100:.1f} & "
                  f"{s_post['bleu']*100:.1f} & {s_post['meteor']*100:.1f} & {s_post['bertscore']*100:.1f} \\\\")

        if task != 'tldr':
            print(r"\midrule")

    print(r"\bottomrule")
    print(r"\end{tabular}}")
    print(r"\end{table*}")

def print_latex_compact_era_table(all_scores, model_order):
    print("\n% ============================================================")
    print("% Table: Compact Cross-Era (R-1, R-L, BERTScore only)")
    print("% ============================================================")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Cross-era evaluation (Abstract task). Performance gap between \prellm and \postllm.}")
    print(r"\label{tab:cross_era_compact}")
    print(r"\resizebox{\linewidth}{!}{%")
    print(r"\begin{tabular}{l|ccc|ccc|c}")
    print(r"\toprule")
    print(r"& \multicolumn{3}{c|}{\textbf{\prellm}} & \multicolumn{3}{c|}{\textbf{\postllm}} & \\")
    print(r"\textbf{Model} & R-1 & R-L & BS & R-1 & R-L & BS & $\Delta$R-1 \\")
    print(r"\midrule")

    for model_name in model_order:
        if model_name not in all_scores:
            continue
        short = model_name.replace("-Instruct", "").replace("Meta-", "")

        for task in ['abstract']:
            pre = all_scores[model_name][task]['pre']
            post = all_scores[model_name][task]['post']
            delta = (post['rouge1'] - pre['rouge1']) * 100
            sign = "+" if delta > 0 else ""

            print(f"{short} & "
                  f"{pre['rouge1']*100:.1f} & {pre['rougeL']*100:.1f} & {pre['bertscore']*100:.1f} & "
                  f"{post['rouge1']*100:.1f} & {post['rougeL']*100:.1f} & {post['bertscore']*100:.1f} & "
                  f"{sign}{delta:.1f} \\\\")

    print(r"\bottomrule")
    print(r"\end{tabular}}")
    print(r"\end{table}")

def main():
    source_data = load_source_data(SOURCE_FILE)
    model_results = load_model_results_multi(MODEL_SOURCE_MAP)

    MODEL_ORDER = [

        "Qwen2-7B-Instruct",
        "Meta-Llama-3-8B-Instruct",
        "Mistral-7B-Instruct-v0.3",

        "Llama-3.1-8B-Instruct",
        "Qwen-7B-Chat",
        "Mistral-7B-Instruct-v0.1",
        "Llama-2-7b-chat-hf",
    ]

    print("\nMerging and computing scores...")

    all_scores = {}
    all_detailed_records = []

    for model_name, results in model_results.items():
        print(f"\nProcessing {model_name}...")

        success_results = {k: v for k, v in results.items() if v.get('status') == 'success'}
        print(f"  Success count: {len(success_results):,}")

        if len(success_results) < 10:
            print(f"  [SKIP] Too few results ({len(success_results)}). Skipping.")
            continue

        records = []
        for pid, result in tqdm(success_results.items(), desc="Extracting"):
            source = source_data.get(pid, {})
            generated = result.get('generated', '')

            gen_abstract, gen_contrib, gen_tldr = extract_generated_fields(generated)

            if gen_abstract is None:
                continue

            venue = source.get('venue', '')
            year = source.get('year', 0)

            ref_abstract = to_string(source.get('abstract', ''))
            ref_contrib = to_string(source.get('contributions', ''))
            ref_tldr = to_string(source.get('tldr', ''))

            gen_abstract = to_string(gen_abstract)
            gen_contrib = to_string(gen_contrib)
            gen_tldr = to_string(gen_tldr)

            records.append({
                'id': pid,
                'year': year,
                'venue': venue,
                'era': 'pre' if is_pre_llm(venue, year) else 'post',
                'gen_abstract': gen_abstract,
                'gen_contrib': gen_contrib,
                'gen_tldr': gen_tldr,
                'ref_abstract': ref_abstract,
                'ref_contrib': ref_contrib,
                'ref_tldr': ref_tldr,
            })

        print(f"  Valid records: {len(records):,}")

        if len(records) < 10:
            print(f"  [SKIP] Too few valid records.")
            continue

        print("  Computing N-gram metrics (ROUGE, BLEU, METEOR)...")
        for rec in tqdm(records, desc="N-gram metrics"):
            for prefix, gen_key, ref_key in [
                ('abs', 'gen_abstract', 'ref_abstract'),
                ('contrib', 'gen_contrib', 'ref_contrib'),
                ('tldr', 'gen_tldr', 'ref_tldr'),
            ]:
                if rec[gen_key] and rec[ref_key]:
                    r = compute_rouge(rec[gen_key], rec[ref_key])
                    rec[f'{prefix}_rouge1'] = r['rouge1']
                    rec[f'{prefix}_rouge2'] = r['rouge2']
                    rec[f'{prefix}_rougeL'] = r['rougeL']
                    rec[f'{prefix}_bleu'] = compute_bleu(rec[gen_key], rec[ref_key])
                    rec[f'{prefix}_meteor'] = compute_meteor(rec[gen_key], rec[ref_key])
                else:
                    rec[f'{prefix}_rouge1'] = rec[f'{prefix}_rouge2'] = rec[f'{prefix}_rougeL'] = 0
                    rec[f'{prefix}_bleu'] = rec[f'{prefix}_meteor'] = 0

        print("  Computing BERTScore...")
        for prefix, gen_key, ref_key in [
            ('abs', 'gen_abstract', 'ref_abstract'),
            ('contrib', 'gen_contrib', 'ref_contrib'),
            ('tldr', 'gen_tldr', 'ref_tldr'),
        ]:
            preds = [r[gen_key] for r in records if r[gen_key] and r[ref_key]]
            refs = [r[ref_key] for r in records if r[gen_key] and r[ref_key]]
            bs = compute_bertscore_batch(preds, refs) if preds else []

            idx = 0
            for rec in records:
                if rec[gen_key] and rec[ref_key] and idx < len(bs):
                    rec[f'{prefix}_bertscore'] = bs[idx]
                    idx += 1
                else:
                    rec[f'{prefix}_bertscore'] = 0

            rec['model'] = model_name

        for rec in records:
            rec['model'] = model_name

        detailed_csv_path = os.path.join(OUTPUT_DIR, f"{model_name}_detailed_scores.csv")
        csv_columns = [
            'id', 'model', 'year', 'venue', 'era',
            'abs_rouge1', 'abs_rouge2', 'abs_rougeL', 'abs_bleu', 'abs_meteor', 'abs_bertscore',
            'contrib_rouge1', 'contrib_rouge2', 'contrib_rougeL', 'contrib_bleu', 'contrib_meteor', 'contrib_bertscore',
            'tldr_rouge1', 'tldr_rouge2', 'tldr_rougeL', 'tldr_bleu', 'tldr_meteor', 'tldr_bertscore',
        ]

        with open(detailed_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=csv_columns, extrasaction='ignore')
            writer.writeheader()
            for rec in records:
                writer.writerow(rec)
        print(f"  Saved: {detailed_csv_path}")

        def build_score_dicts(records, task_prefix, gen_key, ref_key):
            pre = [{'rouge1': r[f'{task_prefix}_rouge1'], 'rouge2': r[f'{task_prefix}_rouge2'],
                    'rougeL': r[f'{task_prefix}_rougeL'], 'bleu': r[f'{task_prefix}_bleu'],
                    'meteor': r[f'{task_prefix}_meteor'], 'bertscore': r[f'{task_prefix}_bertscore']}
                   for r in records if r['era'] == 'pre' and r[gen_key] and r[ref_key]]
            post = [{'rouge1': r[f'{task_prefix}_rouge1'], 'rouge2': r[f'{task_prefix}_rouge2'],
                     'rougeL': r[f'{task_prefix}_rougeL'], 'bleu': r[f'{task_prefix}_bleu'],
                     'meteor': r[f'{task_prefix}_meteor'], 'bertscore': r[f'{task_prefix}_bertscore']}
                    for r in records if r['era'] == 'post' and r[gen_key] and r[ref_key]]
            return pre, post

        abs_pre, abs_post = build_score_dicts(records, 'abs', 'gen_abstract', 'ref_abstract')
        con_pre, con_post = build_score_dicts(records, 'contrib', 'gen_contrib', 'ref_contrib')
        tld_pre, tld_post = build_score_dicts(records, 'tldr', 'gen_tldr', 'ref_tldr')

        all_scores[model_name] = {
            'abstract': {
                'pre': avg_scores(abs_pre), 'post': avg_scores(abs_post),
                'all': avg_scores(abs_pre + abs_post),
                'n_pre': len(abs_pre), 'n_post': len(abs_post),
            },
            'contrib': {
                'pre': avg_scores(con_pre), 'post': avg_scores(con_post),
                'all': avg_scores(con_pre + con_post),
                'n_pre': len(con_pre), 'n_post': len(con_post),
            },
            'tldr': {
                'pre': avg_scores(tld_pre), 'post': avg_scores(tld_post),
                'all': avg_scores(tld_pre + tld_post),
                'n_pre': len(tld_pre), 'n_post': len(tld_post),
            },
        }

        all_detailed_records.extend(records)

    all_csv_path = os.path.join(OUTPUT_DIR, "all_models_detailed_scores.csv")
    csv_columns = [
        'id', 'model', 'year', 'venue', 'era',
        'abs_rouge1', 'abs_rouge2', 'abs_rougeL', 'abs_bleu', 'abs_meteor', 'abs_bertscore',
        'contrib_rouge1', 'contrib_rouge2', 'contrib_rougeL', 'contrib_bleu', 'contrib_meteor', 'contrib_bertscore',
        'tldr_rouge1', 'tldr_rouge2', 'tldr_rougeL', 'tldr_bleu', 'tldr_meteor', 'tldr_bertscore',
    ]
    with open(all_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns, extrasaction='ignore')
        writer.writeheader()
        for rec in all_detailed_records:
            writer.writerow(rec)
    print(f"\nSaved combined: {all_csv_path}")

    agg_csv_path = os.path.join(OUTPUT_DIR, "aggregate_scores.csv")
    agg_rows = []
    for model_name in sorted(all_scores.keys()):
        for task in ['abstract', 'contrib', 'tldr']:
            for era in ['pre', 'post', 'all']:
                scores = all_scores[model_name][task][era]
                if era == 'all':
                    n = all_scores[model_name][task]['n_pre'] + all_scores[model_name][task]['n_post']
                else:
                    n = all_scores[model_name][task].get(f'n_{era}', 0)
                agg_rows.append({
                    'model': model_name, 'task': task, 'era': era, 'n': n,
                    **{k: scores[k] for k in ['rouge1', 'rouge2', 'rougeL', 'bleu', 'meteor', 'bertscore']}
                })

    with open(agg_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'task', 'era', 'n', 'rouge1', 'rouge2', 'rougeL', 'bleu', 'meteor', 'bertscore'])
        writer.writeheader()
        writer.writerows(agg_rows)
    print(f"Saved aggregate: {agg_csv_path}")

    json_path = os.path.join(OUTPUT_DIR, "scores_summary.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_scores, f, indent=2, ensure_ascii=False)

    print("\n" + "="*140)
    print("RESULTS SUMMARY")
    print("="*140)

    for task in ['abstract', 'contrib', 'tldr']:
        print(f"\n### {task.upper()} ###")
        print("-"*140)
        print(f"{'Model':<30} | {'Era':<6} | {'N':>8} | {'R-1':>6} | {'R-2':>6} | {'R-L':>6} | {'BLEU':>6} | {'MTR':>6} | {'BS':>6}")
        print("-"*140)

        for model_name in MODEL_ORDER:
            if model_name not in all_scores:
                continue
            scores = all_scores[model_name][task]
            for era in ['pre', 'post', 'all']:
                n = scores[f'n_{era}'] if era != 'all' else scores['n_pre'] + scores['n_post']
                r = scores[era]
                print(f"{model_name:<30} | {era.upper():<6} | {n:>8,} | "
                      f"{r['rouge1']*100:>5.1f} | {r['rouge2']*100:>5.1f} | {r['rougeL']*100:>5.1f} | "
                      f"{r['bleu']*100:>5.1f} | {r['meteor']*100:>5.1f} | {r['bertscore']*100:>5.1f}")
            print()

    print_latex_main_table(all_scores, MODEL_ORDER)
    print_latex_era_table(all_scores, MODEL_ORDER)
    print_latex_compact_era_table(all_scores, MODEL_ORDER)

    print("\n" + "="*80)
    print("OUTPUT FILES")
    print("="*80)
    for model_name in sorted(all_scores.keys()):
        n = all_scores[model_name]['abstract']['n_pre'] + all_scores[model_name]['abstract']['n_post']
        print(f"  {model_name}: {n:,} papers → {OUTPUT_DIR}/{model_name}_detailed_scores.csv")
    print(f"\n  Combined: {all_csv_path}")
    print(f"  Aggregate: {agg_csv_path}")
    print(f"  JSON: {json_path}")
    print("\nDone!")

if __name__ == "__main__":
    main()
