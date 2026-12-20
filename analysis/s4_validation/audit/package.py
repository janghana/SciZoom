import json, os, random, re, sys, collections, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.corpus import load_corpus, V1, SEED, ROOT

OUT = f"{V1}/02_human_eval"
os.makedirs(OUT, exist_ok=True)
PREVIEW_CHARS = 10000
N_LLM, N_AUTHOR = 150, 50
t0 = time.time()

prev = {d["id"] for d in json.load(open(f"{ROOT}/human_eval_50_samples.json"))}
print(f"[exclude] {len(prev)} papers from the published 50-paper evaluation")

spans = json.load(open(f"{OUT}/stage1_spans.json"))
print(f"[spans] Stage-1 spans available for {len(spans)} papers")

corpus = load_corpus(with_text=True)
by_src = collections.defaultdict(list)
for p in corpus:
    if p["id"] in prev:
        continue
    by_src[p.get("contrib_source")].append(p)
print(f"[pool] llm_generated={len(by_src['llm_generated'])} "
      f"rule_validated={len(by_src['rule_validated'])}")

rng = random.Random(SEED)
sel_llm = rng.sample(sorted(by_src["llm_generated"], key=lambda p: p["id"]), N_LLM)
sel_aut = rng.sample(sorted(by_src["rule_validated"], key=lambda p: p["id"]), N_AUTHOR)
print(f"[sample] {len(sel_llm)} llm_generated + {len(sel_aut)} author-written")

def mask_contrib_span(text, pid):
    sp = spans.get(pid)
    if not sp:
        return text, 0, "no_stage1_span"
    out, n = text, 0
    ctx = (sp.get("context_before") or "").strip()
    for frag in list(sp.get("rule_contribs") or []) + ([ctx] if ctx else []):
        frag = (frag or "").strip()
        if len(frag) < 25:
            continue
        probe = frag[:160]
        i = out.find(probe)
        if i == -1:
            probe = re.sub(r"\s+", " ", frag)[:120]
            i = re.sub(r"\s+", " ", out).find(probe)
            if i == -1:
                continue
            out = re.sub(r"\s+", " ", out)
        end = min(len(out), i + len(frag))
        out = out[:i] + "[CONTRIBUTION LIST REMOVED]" + out[end:]
        n += 1
    return out, n, ("masked" if n else "span_not_found_in_text")

items, key, mask_stats = [], {}, collections.Counter()
for p, src in [(p, "llm_generated") for p in sel_llm] + \
              [(p, "rule_validated") for p in sel_aut]:
    ft = p.get("full_text") or ""
    if src == "rule_validated":
        ft, nmask, status = mask_contrib_span(ft, p["id"])
        mask_stats[status] += 1
    else:
        nmask, status = 0, "not_applicable"
    items.append({
        "id": p["id"], "title": p["title"], "abstract": p["abstract"],
        "contributions": p["contributions"],
        "contrib_count": len(p["contributions"]),
        "full_text_preview": ft[:PREVIEW_CHARS] if ft else "NO_FULL_TEXT",
        "has_full_text": bool(ft),
    })
    key[p["id"]] = {"contrib_source": src, "venue": p["venue"], "year": p["year"],
                    "era": p["era"], "n_spans_masked": nmask, "mask_status": status}
print(f"[mask] author-written masking: {dict(mask_stats)}")

rng.shuffle(items)
order = [it["id"] for it in items]
for i, it in enumerate(items):
    it["idx"] = i

json.dump(items, open(f"{OUT}/annotation_items.json", "w"), indent=2, ensure_ascii=False)
json.dump(order, open(f"{OUT}/annotation_order.json", "w"), indent=2)
json.dump(key, open(f"{OUT}/key_DO_NOT_OPEN.json", "w"), indent=2)
for name, blank in (("annotator_C", "C"), ("annotator_D", "D")):
    tmpl = [{"idx": it["idx"], "title": it["title"],
             "per_contrib": ["" for _ in it["contributions"]],
             "overall": "", "reason": ""} for it in items]
    json.dump(tmpl, open(f"{OUT}/{name}_TEMPLATE.json", "w"), indent=2, ensure_ascii=False)

n_items = sum(it["contrib_count"] for it in items)
print(f"[write] {len(items)} papers, {n_items} contribution items, "
      f"{sum(1 for i in items if not i['has_full_text'])} without full text")
first50 = items[:50]
k = collections.Counter(key[i["id"]]["contrib_source"] for i in first50)
print(f"[check] source mix in the first 50 of the fixed order: {dict(k)} "
      f"(expected ~37/13 at the 150:50 pool ratio)")
json.dump({"seed": SEED, "n_llm_generated": N_LLM, "n_author_written": N_AUTHOR,
           "preview_chars": PREVIEW_CHARS, "excluded_previous": sorted(prev),
           "scale": ["S = Supported", "P = Partially supported", "U = Unsupported"],
           "paper_level_rule": "worst rating among the paper's contribution items"},
          open(f"{OUT}/run_config.json", "w"), indent=2)
print(f"[done] {time.time()-t0:.0f}s -> {OUT}")
