import argparse, collections, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SZ = os.environ.get("SCIZOOM_ROOT", ".")
V1 = f"{SZ}/NAACL2026/v1"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_NEW_TOKENS_STAGE3 = 256
MAX_INPUT_TOKENS = 2048

def extract_intro_last_paragraph(text):
    if not text:
        return None
    intro_pattern = (r'(?:1\s+)?INTRODUCTION\s*\n(.+?)'
                     r'(?:\n\s*(?:2\s+)?(?:RELATED\s+WORK|BACKGROUND|PRELIMINARIES|METHOD))')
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

def get_generation_prompt(abstract, intro_last):
    context = f"Abstract: {abstract}"
    if intro_last:
        context += f"\n\nIntroduction (last paragraph): {intro_last[:1200]}"
    return f"""{context}

Extract 2-5 key research contributions. Output as JSON array:
["contribution 1", "contribution 2", ...]"""

def parse_contributions_json(text):
    if not text:
        return []
    match = re.search(r'\[.+?\]', text, re.DOTALL)
    if match:
        try:
            contributions = json.loads(match.group())
            if isinstance(contributions, list):
                return [c for c in contributions if isinstance(c, str) and len(c) > 20]
        except Exception:
            pass
    lines = text.split('\n')
    contributions = []
    for line in lines:
        line = re.sub(r'^[\d\.\-\*•\"]+\s*', '', line.strip())
        line = line.strip('",')
        if len(line) > 30:
            contributions.append(line)
    return contributions[:5]

def mask_contrib_span(text, pid, spans):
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

def norm(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", default="test", choices=["test", "rest", "all"])
    ap.add_argument("--mask-mode", default="document", choices=["document", "intro"],
                    help="document: mask_contrib_span over the whole full_text, then "
                         "re-extract the intro last paragraph from it -- the literal "
                         "reading of the instruction. intro: take the stored "
                         "intro_last_para (the one the published Stage 3 used) and apply "
                         "the same fragment removal to that string, which keeps the "
                         "published input construction intact. The document mode "
                         "collapses whitespace for 99% of papers, which destroys the "
                         "paragraph structure the intro regex needs, so the two modes "
                         "are both reported.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu-mem-util", type=float, default=0.45)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--model", default=MODEL,
                    help="the Stage-3 generator; the default is the published one")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--test-only", action="store_true",
                    help="restrict to the test split, for the strong-model arm")
    args = ap.parse_args()

    from common.corpus import load_corpus, load_split
    t0 = time.time()
    spans = json.load(open(f"{V1}/02_human_eval/stage1_spans.json"))
    print(f"[spans] Stage-1 spans for {len(spans)} papers", flush=True)
    stored_intro = {}
    PRE = f"{SZ}/SciZoom/pre_analysis"
    for sf in ("stage1_rulebased.jsonl", "stage2_validated.jsonl",
               "stage3_generated.jsonl", "iclr2023_stage1.jsonl",
               "iclr2023_stage2.jsonl", "iclr2023_stage3.jsonl"):
        path = f"{PRE}/{sf}"
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            for line in fh:
                d = json.loads(line)
                if d.get("intro_last_para"):
                    stored_intro[d["id"]] = d["intro_last_para"]
    print(f"[intro] stored intro_last_para for {len(stored_intro)} papers", flush=True)
    corpus = load_corpus(with_text=True)
    split = load_split()
    pool = [p for p in corpus if p.get("contrib_source") == "rule_validated"]
    pool.sort(key=lambda p: p["id"])
    print(f"[pool] author-written papers: {len(pool)}", flush=True)
    if args.population == "test":
        pool = [p for p in pool if split.get(p["id"]) == "test"]
    elif args.population == "rest":
        pool = [p for p in pool if split.get(p["id"]) != "test"]
    print(f"[pool] population={args.population}: {len(pool)} papers", flush=True)
    if args.limit:
        pool = pool[: args.limit]
        print(f"[pool] smoke test: {len(pool)}", flush=True)

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
        print(f"[resume] {len(done)} already written", flush=True)
    queue = [p for p in pool if p["id"] not in done]
    if not queue:
        print("[done] nothing to do")
        return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tkw = {}
    if args.no_thinking and getattr(tok, "chat_template", None) \
            and "enable_thinking" in tok.chat_template:
        tkw["enable_thinking"] = False
    print(f"[setup] model={args.model} template_kwargs={tkw}", flush=True)

    stats = collections.Counter()
    recs = []
    for p in queue:
        ft = p.get("full_text") or ""
        intro_orig = stored_intro.get(p["id"]) or extract_intro_last_paragraph(ft)
        if args.mask_mode == "document":
            masked, nmask, status = mask_contrib_span(ft, p["id"], spans)
            intro_masked = extract_intro_last_paragraph(masked)
        else:
            masked, nmask, status = mask_contrib_span(intro_orig or "", p["id"], spans)
            intro_masked = masked or None
        stats[status] += 1
        stats["intro_found_masked" if intro_masked else "intro_missing_masked"] += 1
        stats["intro_found_original" if intro_orig else "intro_missing_original"] += 1
        if re.search(r"\n", masked) is None and re.search(r"\n", ft) is not None:
            stats["whitespace_collapsed_by_masking"] += 1
        prompt = get_generation_prompt(p.get("abstract") or "", intro_masked)
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True,
                                       **tkw)
        ids = tok(chat, add_special_tokens=False)["input_ids"][:MAX_INPUT_TOKENS]

        gi = norm(prompt)
        items = [str(x) for x in (p.get("contributions") or []) if str(x).strip()]
        hits = [norm(x) in gi for x in items]
        recs.append({"paper": p, "ids": ids, "prompt": prompt,
                     "n_spans_masked": nmask, "mask_status": status,
                     "intro_found": bool(intro_masked),
                     "intro_found_original": bool(intro_orig),
                     "whitespace_collapsed": re.search(r"\n", masked) is None
                                             and re.search(r"\n", ft) is not None,
                     "intro_changed_by_masking": intro_masked != intro_orig,
                     "leak_items": int(sum(hits)), "n_items": len(items),
                     "leak_any": bool(any(hits)), "leak_all": bool(items and all(hits)),
                     "input_tokens": len(ids)})
    print(f"[mask] {dict(stats)}", flush=True)
    la = sum(r["leak_any"] for r in recs)
    li = sum(r["leak_items"] for r in recs); ti = sum(r["n_items"] for r in recs)
    print(f"[leak] papers with any author item verbatim in the generator input: "
          f"{la}/{len(recs)} = {la/len(recs)*100:.2f}%; items {li}/{ti} = "
          f"{li/max(ti,1)*100:.2f}%", flush=True)
    for r in recs[:3]:
        print(f"[example prompt] id={r['paper']['id']} tokens={r['input_tokens']} "
              f"{r['prompt'][:300]!r}", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=1,
              gpu_memory_utilization=args.gpu_mem_util,
              max_model_len=args.max_model_len, trust_remote_code=True,
              enforce_eager=False, enable_chunked_prefill=True)
    params = SamplingParams(temperature=0.0, top_p=1.0,
                            max_tokens=MAX_NEW_TOKENS_STAGE3)

    B = 512
    shown = 0
    with open(args.out, "a", encoding="utf-8") as fout:
        for i in range(0, len(recs), B):
            chunk = recs[i:i + B]
            outs = llm.generate([{"prompt_token_ids": r["ids"]} for r in chunk], params)
            for r, o in zip(chunk, outs):
                resp = o.outputs[0].text.strip()
                gen = parse_contributions_json(resp)
                p = r["paper"]
                fout.write(json.dumps({
                    "id": p["id"], "venue": p["venue"], "year": p["year"],
                    "era": p["era"], "split": split.get(p["id"]),
                    "author_contributions": [str(x) for x in (p.get("contributions") or [])],
                    "gen_contributions": gen, "stage3_response": resp,
                    "generator_input": r["prompt"],
                    "mask_mode": args.mask_mode,
                    "n_spans_masked": r["n_spans_masked"],
                    "mask_status": r["mask_status"], "intro_found": r["intro_found"],
                    "intro_found_original": r["intro_found_original"],
                    "whitespace_collapsed": r["whitespace_collapsed"],
                    "intro_changed_by_masking": r["intro_changed_by_masking"],
                    "leak_items": r["leak_items"], "leak_any": r["leak_any"],
                    "leak_all": r["leak_all"], "n_author_items": r["n_items"],
                    "input_tokens": r["input_tokens"],
                }, ensure_ascii=False) + "\n")
                if shown < 3 and gen:
                    shown += 1
                    print(f"[example {shown}] id={p['id']} gen={gen}", flush=True)
            fout.flush(); os.fsync(fout.fileno())
            seen = i + len(chunk)
            el = time.time() - t0
            print(f"[progress] {seen}/{len(recs)} {el:.0f}s "
                  f"ETA {(len(recs)-seen)/max(seen/max(el,1e-9),1e-9)/60:.1f} min",
                  flush=True)
    json.dump({"model": args.model, "max_new_tokens": MAX_NEW_TOKENS_STAGE3,
               "max_input_tokens": MAX_INPUT_TOKENS, "decoding": "greedy",
               "population": args.population, "mask_mode": args.mask_mode,
               "n_papers": len(recs),
               "mask_stats": dict(stats),
               "leak_papers_any": la, "leak_items": li, "leak_items_total": ti},
              open(args.out + ".stats.json", "w"), indent=2)
    print(f"[done] {len(recs)} papers, {time.time()-t0:.0f}s -> {args.out}")

if __name__ == "__main__":
    main()
