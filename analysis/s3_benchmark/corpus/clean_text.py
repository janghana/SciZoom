import json
import re
from tqdm import tqdm
from difflib import SequenceMatcher

INPUT_FILE = "../scizoom_text.jsonl"
OUTPUT_FILE = "../scizoom_text_clean.jsonl"

THRESHOLD_LOW = 50
THRESHOLD_HIGH = 4000

def similarity(a, b):
    if not a or not b:
        return 0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def find_abstract_in_text(full_text, meta_abstract, window_size=500):
    if not meta_abstract or len(meta_abstract) < 50:
        return None

    meta_clean = ' '.join(meta_abstract.split()).lower()
    text_clean = ' '.join(full_text.split()).lower()

    search_phrase = meta_clean[:200]
    idx = text_clean.find(search_phrase[:100])

    if idx != -1:

        intro_patterns = [
            r'\n\s*1[\.\s]+introduction',
            r'\n\s*introduction\s*\n',
            r'\n\s*1\s+introduction',
        ]

        for pattern in intro_patterns:
            match = re.search(pattern, text_clean[idx:], re.IGNORECASE)
            if match:
                end_idx = idx + match.start()
                return (idx, end_idx)

        estimated_end = idx + len(meta_abstract) + 100
        return (idx, min(estimated_end, len(text_clean)))

    best_sim = 0
    best_idx = -1
    step = 100

    for i in range(0, min(len(text_clean), 5000), step):
        window = text_clean[i:i + len(meta_clean)]
        sim = similarity(meta_clean[:300], window[:300])
        if sim > best_sim:
            best_sim = sim
            best_idx = i

    if best_sim > 0.6:
        estimated_end = best_idx + len(meta_abstract) + 100
        return (best_idx, min(estimated_end, len(text_clean)))

    return None

def remove_abstract_section(text, meta_abstract=None):
    if not text:
        return "", 0, "empty"

    original_len = len(text)

    pattern = r"(ABSTRACT|Abstract|abstract).*?(1\s+INTRODUCTION|INTRODUCTION|Introduction|introduction)"
    cleaned_text = re.sub(pattern, r"\2", text, count=1, flags=re.DOTALL | re.IGNORECASE)
    diff_len = original_len - len(cleaned_text)

    if THRESHOLD_LOW <= diff_len <= THRESHOLD_HIGH:
        return cleaned_text, diff_len, "regex_ok"

    if diff_len > THRESHOLD_HIGH and meta_abstract:

        location = find_abstract_in_text(text, meta_abstract)

        if location:
            start_idx, end_idx = location

            cleaned_text = text[:start_idx] + text[end_idx:]
            diff_len = original_len - len(cleaned_text)
            return cleaned_text, diff_len, "meta_fallback"
        else:

            return text, 0, "meta_not_found"

    if diff_len < THRESHOLD_LOW:
        return cleaned_text, diff_len, "no_abstract_section"

    return cleaned_text, diff_len, "regex_ok"

stats = {
    "regex_ok": 0,
    "meta_fallback": 0,
    "meta_not_found": 0,
    "no_abstract_section": 0,
    "empty": 0,
}
suspicious_low = []
suspicious_high = []
processed_count = 0

print(f"Processing {INPUT_FILE}...")

with open(INPUT_FILE, 'r', encoding='utf-8') as fin, \
     open(OUTPUT_FILE, 'w', encoding='utf-8') as fout:

    lines = fin.readlines()
    for line in tqdm(lines):
        try:
            data = json.loads(line)
            original_text = data.get('full_text', '')
            meta_abstract = data.get('abstract', '')
            paper_id = data.get('id', 'Unknown')

            cleaned_text, diff_len, method = remove_abstract_section(
                original_text,
                meta_abstract
            )

            stats[method] += 1

            if diff_len < THRESHOLD_LOW and method != "empty":
                suspicious_low.append(f"{paper_id} (Removed: {diff_len}, Method: {method})")
            elif diff_len > THRESHOLD_HIGH:
                suspicious_high.append(f"{paper_id} (Removed: {diff_len}, Method: {method})")

            data['full_text'] = cleaned_text
            data['_cleaning_method'] = method
            data['_chars_removed'] = diff_len
            fout.write(json.dumps(data, ensure_ascii=False) + "\n")
            processed_count += 1

        except json.JSONDecodeError:
            continue

print(f"\nTotal Processed: {processed_count}")

print("\n[STATS] Cleaning Methods:")
for method, count in stats.items():
    print(f"  {method}: {count}")

print("\n[WARNING] Too Little Removed (< 50 chars):")
if suspicious_low:
    print(f"Count: {len(suspicious_low)}")
    for item in suspicious_low[:10]:
        print(f" - {item}")
else:
    print("None")

print("\n[WARNING] Too Much Removed (> 4000 chars):")
if suspicious_high:
    print(f"Count: {len(suspicious_high)}")
    for item in suspicious_high[:10]:
        print(f" - {item}")
else:
    print("None")
