import json
import re
import os
import argparse
import torch
from tqdm import tqdm
from datetime import datetime
from typing import List, Dict, Optional, Tuple

BASE_DIR = "${HOME_ROOT}/data/${USER}/SciZoom/pre_analysis"
INPUT_FILE = os.path.join(BASE_DIR, "iclr_2023_text.jsonl")

STAGE1_FILE = os.path.join(BASE_DIR, "iclr2023_stage1.jsonl")
STAGE2_FILE = os.path.join(BASE_DIR, "iclr2023_stage2.jsonl")
STAGE3_FILE = os.path.join(BASE_DIR, "iclr2023_stage3.jsonl")
FINAL_FILE = os.path.join(BASE_DIR, "iclr_2023_contributions.jsonl")

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
BATCH_SIZE = 32
MAX_NEW_TOKENS_STAGE2 = 10
MAX_NEW_TOKENS_STAGE3 = 256

def find_contribution_section(text: str) -> Tuple[Optional[str], Optional[str]]:
    if not text:
        return None, None

    start_patterns = [
        (r'((?:our|the|main|key|primary)?\s*contributions?\s+(?:of\s+this\s+(?:paper|work)\s+)?(?:are|include|can\s+be\s+summarized)\s*[:\.]?\s*)', True),
        (r'((?:we|this\s+paper)\s+(?:make|present|propose|introduce)s?\s+(?:the\s+following\s+)?contributions?\s*[:\.]?\s*)', True),
        (r'((?:in\s+summary|to\s+summarize)[,\s]+(?:we|our)\s+contribut[^.]*\.?\s*)', True),
    ]

    for pattern, capture_context in start_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            context = match.group(1).strip() if capture_context else None
            start_idx = match.end()
            end_idx = min(start_idx + 3000, len(text))

            section_pattern = r'\n\s*(?:\d+\.?\s+)?(?:related\s+work|background|preliminar|method|approach|experiment|model|problem|notation)\s*\n'
            section_match = re.search(section_pattern, text[start_idx:end_idx], re.IGNORECASE)
            if section_match:
                end_idx = start_idx + section_match.start()

            return text[start_idx:end_idx], context

    return None, None

def extract_intro_last_paragraph(text: str) -> Optional[str]:
    if not text:
        return None

    intro_pattern = r'(?:1\s+)?INTRODUCTION\s*\n(.+?)(?:\n\s*(?:2\s+)?(?:RELATED\s+WORK|BACKGROUND|PRELIMINARIES|METHOD))'
    match = re.search(intro_pattern, text, re.IGNORECASE | re.DOTALL)

    if match:
        intro_text = match.group(1)
        paragraphs = re.split(r'\n\s*\n', intro_text)
        if paragraphs:
            last_para = paragraphs[-1].strip()
            if len(last_para) < 200 and len(paragraphs) > 1:
                last_para = paragraphs[-2].strip() + "\n" + last_para
            return last_para[:2000]

    return None

def extract_bullet_points(text: str) -> List[str]:
    if not text:
        return []

    contributions = []

    bullet_pattern = r'•\s*(.+?)(?=•|\n\s*\n|\n[A-Z0-9]|\Z)'
    matches = re.findall(bullet_pattern, text, re.DOTALL)
    if matches:
        for m in matches:
            item = clean_contribution(m)
            if item and 30 < len(item) < 800:
                contributions.append(item)
        if len(contributions) >= 2:
            return contributions[:5]

    paren_pattern = r'\((?:\d+|[ivx]+)\)\s*(.+?)(?=\(\d+\)|\([ivx]+\)|\n\s*\n|\Z)'
    matches = re.findall(paren_pattern, text, re.IGNORECASE | re.DOTALL)
    if matches:
        for m in matches:
            item = clean_contribution(m)
            if item and 30 < len(item) < 800:
                contributions.append(item)
        if len(contributions) >= 2:
            return contributions[:5]

    num_paren_pattern = r'(?:^|\n)\s*(\d+)\)\s*(.+?)(?=\n\s*\d+\)|\n\s*\n|\Z)'
    matches = re.findall(num_paren_pattern, text, re.DOTALL)
    if matches:
        for m in matches:
            item = clean_contribution(m[-1])
            if item and 30 < len(item) < 800:
                contributions.append(item)
        if len(contributions) >= 2:
            return contributions[:5]

    ordinal_pattern = r'(?:First|Second|Third|Fourth|Finally)[ly,]*[,:]?\s+[Ww]e\s+(.+?)(?=(?:First|Second|Third|Fourth|Finally)[ly,]*|\n\s*\n|\Z)'
    matches = re.findall(ordinal_pattern, text, re.IGNORECASE | re.DOTALL)
    if matches:
        for m in matches:
            item = clean_contribution(m)
            if item and 30 < len(item) < 800:
                contributions.append(item)
        if len(contributions) >= 2:
            return contributions[:5]

    return contributions[:5]

def clean_contribution(text: str) -> Optional[str]:
    if not text:
        return None
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    text = re.sub(r'^[\s\-–—:,;]+', '', text)
    text = re.sub(r'\s+(?:and|or|which|that|where)?\s*$', '', text)
    return text.strip()

def run_stage1():
    print("=" * 60)
    print("Stage 1: Rule-based Extraction (ICLR 2023)")
    print("=" * 60)

    start_time = datetime.now()

    data = []
    if not os.path.exists(INPUT_FILE):
        print(f"Input file not found: {INPUT_FILE}")
        return {}

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except:
                pass

    print(f"Total papers: {len(data)}")

    stats = {'total': len(data), 'stage1_success': 0, 'stage1_fail': 0}

    with open(STAGE1_FILE, 'w', encoding='utf-8') as f_out:
        for entry in tqdm(data, desc="Stage 1"):
            full_text = entry.get('full_text', '')
            abstract = entry.get('abstract', '')

            contrib_section, context_before = find_contribution_section(full_text)
            rule_contribs = []
            if contrib_section:
                rule_contribs = extract_bullet_points(contrib_section)

            intro_last = extract_intro_last_paragraph(full_text)
            stage1_success = len(rule_contribs) >= 2

            if stage1_success:
                stats['stage1_success'] += 1
            else:
                stats['stage1_fail'] += 1

            result = {
                'id': entry['id'],
                'venue': entry['venue'],
                'year': entry['year'],
                'title': entry['title'],
                'abstract': abstract,
                'tldr': entry.get('tldr'),
                'keywords': entry.get('keywords', []),
                'authors': entry.get('authors', []),
                'rule_contribs': rule_contribs,
                'context_before': context_before,
                'intro_last_para': intro_last,
                'stage1_success': stage1_success,
            }

            f_out.write(json.dumps(result, ensure_ascii=False) + '\n')

    elapsed = datetime.now() - start_time
    print(f"\nStage 1 Complete!")
    print(f"  Success: {stats['stage1_success']} ({100*stats['stage1_success']/stats['total']:.1f}%)")
    print(f"  Failed: {stats['stage1_fail']} ({100*stats['stage1_fail']/stats['total']:.1f}%)")
    print(f"  Time: {elapsed}")

    return stats

class QwenLLM:
    def __init__(self, model_name: str = MODEL_NAME):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side='left'
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        print("Model loaded!")

    def generate_batch(self, prompts: List[str], max_new_tokens: int = 256) -> List[str]:
        results = []

        for i in tqdm(range(0, len(prompts), BATCH_SIZE), desc="Generating"):
            batch = prompts[i:i+BATCH_SIZE]

            messages_batch = [[{"role": "user", "content": p}] for p in batch]
            texts = [
                self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                ) for msgs in messages_batch
            ]

            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048
            ).to(self.model.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            for j, output in enumerate(outputs):
                input_len = inputs['input_ids'][j].shape[0]
                response = self.tokenizer.decode(
                    output[input_len:],
                    skip_special_tokens=True
                )
                results.append(response.strip())

        return results

def get_validation_prompt(context: str, contributions: List[str]) -> str:
    contrib_text = "\n".join([f"- {c}" for c in contributions])
    return f"""Context: "{context}"

Extracted items:
{contrib_text}

Are these valid research contributions? Answer only "yes" or "no"."""

def run_stage2():
    print("=" * 60)
    print("Stage 2: LLM Validation (ICLR 2023)")
    print("=" * 60)

    data = []
    with open(STAGE1_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except:
                pass

    to_validate = [d for d in data if d['stage1_success']]
    already_failed = [d for d in data if not d['stage1_success']]

    print(f"To validate: {len(to_validate)}")
    print(f"Already failed: {len(already_failed)}")

    if not to_validate:
        with open(STAGE2_FILE, 'w', encoding='utf-8') as f_out:
            for entry in already_failed:
                entry['stage2_validated'] = False
                f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')
        return

    llm = QwenLLM(MODEL_NAME)

    prompts = []
    for entry in to_validate:
        context = entry.get('context_before') or 'Research contributions:'
        prompt = get_validation_prompt(context, entry['rule_contribs'])
        prompts.append(prompt)

    responses = llm.generate_batch(prompts, max_new_tokens=MAX_NEW_TOKENS_STAGE2)

    stats = {'validated': 0, 'rejected': 0}

    with open(STAGE2_FILE, 'w', encoding='utf-8') as f_out:
        for entry, response in zip(to_validate, responses):
            is_valid = 'yes' in response.lower()
            entry['stage2_validated'] = is_valid
            entry['stage2_response'] = response

            if is_valid:
                stats['validated'] += 1
                entry['contributions'] = entry['rule_contribs']
                entry['contrib_source'] = 'rule_validated'
            else:
                stats['rejected'] += 1

            f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')

        for entry in already_failed:
            entry['stage2_validated'] = False
            entry['stage2_response'] = 'skipped'
            f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f"\nStage 2 Complete!")
    print(f"  Validated: {stats['validated']}")
    print(f"  Rejected: {stats['rejected']}")

def get_generation_prompt(abstract: str, intro_last: str) -> str:
    context = f"Abstract: {abstract}"
    if intro_last:
        context += f"\n\nIntroduction (last paragraph): {intro_last[:1200]}"

    return f"""{context}

Extract 2-5 key research contributions. Output as JSON array:
["contribution 1", "contribution 2", ...]"""

def parse_contributions_json(text: str) -> List[str]:
    if not text:
        return []

    match = re.search(r'\[.+?\]', text, re.DOTALL)
    if match:
        try:
            contributions = json.loads(match.group())
            if isinstance(contributions, list):
                return [c for c in contributions if isinstance(c, str) and len(c) > 20]
        except:
            pass

    lines = text.split('\n')
    contributions = []
    for line in lines:
        line = re.sub(r'^[\d\.\-\*•\"]+\s*', '', line.strip())
        line = line.strip('",')
        if len(line) > 30:
            contributions.append(line)

    return contributions[:5]

def create_final_entry(entry: Dict) -> Dict:
    return {
        'id': entry['id'],
        'venue': entry['venue'],
        'year': entry['year'],
        'title': entry['title'],
        'abstract': entry.get('abstract', ''),
        'tldr': entry.get('tldr'),
        'keywords': entry.get('keywords', []),
        'authors': entry.get('authors', []),
        'contributions': entry.get('contributions', []),
        'contrib_source': entry.get('contrib_source', 'unknown'),
        'contrib_count': len(entry.get('contributions', [])),
    }

def run_stage3():
    print("=" * 60)
    print("Stage 3: LLM Generation (ICLR 2023)")
    print("=" * 60)

    data = []
    with open(STAGE2_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except:
                pass

    already_done = [d for d in data if d.get('stage2_validated', False)]
    to_generate = [d for d in data if not d.get('stage2_validated', False)]

    print(f"Already done: {len(already_done)}")
    print(f"To generate: {len(to_generate)}")

    if not to_generate:
        with open(FINAL_FILE, 'w', encoding='utf-8') as f_out:
            for entry in already_done:
                f_out.write(json.dumps(create_final_entry(entry), ensure_ascii=False) + '\n')
        return

    llm = QwenLLM(MODEL_NAME)

    prompts = []
    for entry in to_generate:
        prompt = get_generation_prompt(
            entry.get('abstract', ''),
            entry.get('intro_last_para', '')
        )
        prompts.append(prompt)

    responses = llm.generate_batch(prompts, max_new_tokens=MAX_NEW_TOKENS_STAGE3)

    stats = {'success': 0, 'failed': 0}

    with open(STAGE3_FILE, 'w', encoding='utf-8') as f_out:
        for entry, response in zip(to_generate, responses):
            contributions = parse_contributions_json(response)

            if contributions:
                stats['success'] += 1
                entry['contributions'] = contributions
                entry['contrib_source'] = 'llm_generated'
            else:
                stats['failed'] += 1
                entry['contributions'] = []
                entry['contrib_source'] = 'failed'

            entry['stage3_response'] = response
            f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')

    with open(FINAL_FILE, 'w', encoding='utf-8') as f_out:
        for entry in already_done:
            f_out.write(json.dumps(create_final_entry(entry), ensure_ascii=False) + '\n')

        with open(STAGE3_FILE, 'r', encoding='utf-8') as f_in:
            for line in f_in:
                entry = json.loads(line)
                f_out.write(json.dumps(create_final_entry(entry), ensure_ascii=False) + '\n')

    print(f"\nStage 3 Complete!")
    print(f"  Generated: {stats['success']}")
    print(f"  Failed: {stats['failed']}")

def main():
    global MODEL_NAME, BATCH_SIZE

    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=str, default='all', choices=['1', '2', '3', 'all'])
    parser.add_argument('--model', type=str, default=MODEL_NAME)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    if args.model != MODEL_NAME:
        MODEL_NAME = args.model
    if args.batch_size != BATCH_SIZE:
        BATCH_SIZE = args.batch_size

    print(f"Input: {INPUT_FILE}")
    print(f"Model: {MODEL_NAME}")
    print(f"Batch size: {BATCH_SIZE}")
    print()

    if args.stage == '1' or args.stage == 'all':
        run_stage1()

    if args.stage == '2' or args.stage == 'all':
        run_stage2()

    if args.stage == '3' or args.stage == 'all':
        run_stage3()

    if args.stage == 'all' or args.stage == '3':
        print("\n" + "=" * 60)
        print("Final Statistics (ICLR 2023)")
        print("=" * 60)

        if os.path.exists(FINAL_FILE):
            sources = {}
            total = 0
            with open(FINAL_FILE, 'r', encoding='utf-8') as f:
                for line in f:
                    entry = json.loads(line)
                    source = entry.get('contrib_source', 'unknown')
                    sources[source] = sources.get(source, 0) + 1
                    total += 1

            print(f"Total: {total}")
            for source, count in sorted(sources.items()):
                print(f"  {source}: {count} ({100*count/total:.1f}%)")

if __name__ == "__main__":
    main()

'''

CUDA_VISIBLE_DEVICES=6 nohup python extract_iclr2023_contributions.py \
  --stage all \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --batch-size 128 \
  > iclr2023_contrib.log 2>&1 &
'''
