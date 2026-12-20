import json, random

random.seed(42)

print("Loading full texts...")
id2paper = {}
with open('${WORKSPACE_ROOT}/data/SciZoom/SciZoom/scizoom_text_clean.jsonl') as f:
    for line in f:
        d = json.loads(line)
        id2paper[d['id']] = d

print("Loading contributions...")
llm_contribs = []
with open('${WORKSPACE_ROOT}/data/SciZoom/SciZoom/recent/scizoom_contributions.jsonl') as f:
    for line in f:
        d = json.loads(line)
        if d.get('contrib_source') == 'llm_generated':
            llm_contribs.append(d)

print(f"Total LLM-generated: {len(llm_contribs)}")

sampled = random.sample(llm_contribs, 50)

output = []
for s in sampled:
    paper = id2paper.get(s['id'], {})
    full_text = paper.get('full_text', '')

    output.append({
        'id': s['id'],
        'title': s['title'],
        'abstract': s['abstract'],
        'contributions': s['contributions'],
        'contrib_count': s.get('contrib_count', len(s['contributions'])),
        'full_text_preview': full_text[:10000] if full_text else 'NO_FULL_TEXT',
        'has_full_text': bool(full_text)
    })

with open('${WORKSPACE_ROOT}/data/SciZoom/human_eval_50_samples.json', 'w') as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print(f"Saved {len(output)} samples")
print(f"Papers with full text: {sum(1 for o in output if o['has_full_text'])}")
