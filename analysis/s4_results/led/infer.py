import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

MAX_INPUT = 16384
GEN_MAX = {"abs": 512, "contrib": 512, "tldr": 64}
REF_FIELD = {"abs": "abstract", "contrib": "contributions", "tldr": "tldr"}
OMIT = "\n\n... [Content omitted] ...\n\n"

def front_back_tokens(text, tok, budget):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= budget:
        return text, False
    half = budget // 2
    return (tok.decode(ids[:half]) + OMIT + tok.decode(ids[-(budget - half):])), True

def smart_truncate_chars(text, max_chars):
    if len(text) <= max_chars:
        return text, False
    half = max_chars // 2
    return text[:half] + OMIT + text[-half:], True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["abs", "contrib", "tldr"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input-mode", required=True, choices=["led16384", "chars10k"])
    ap.add_argument("--budget-chars", type=int, default=10000)
    ap.add_argument("--system", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from common.corpus import load_corpus, load_split

    t0 = time.time()
    corpus = load_corpus(with_text=True)
    split = load_split()
    rf = REF_FIELD[args.task]
    test = [p for p in corpus if split.get(p["id"]) == "test" and p.get(rf)]
    test.sort(key=lambda p: p["id"])
    print(f"[data] test papers with a {args.task} target: {len(test)}", flush=True)
    if args.limit:
        test = test[: args.limit]
        print(f"[data] smoke test: first {len(test)}", flush=True)

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
        print(f"[resume] {len(done)} already written", flush=True)
    queue = [p for p in test if p["id"] not in done]
    if not queue:
        print("[done] nothing to do")
        return

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.ckpt, dtype=torch.bfloat16)
    model.eval().cuda()
    dev = next(model.parameters()).device
    print(f"[setup] {args.ckpt} on {dev}, input_mode={args.input_mode}", flush=True)

    n_trunc = 0
    inputs = {}
    for p in queue:
        txt = p.get("full_text") or ""
        if args.input_mode == "chars10k":
            s, cut = smart_truncate_chars(txt, args.budget_chars)
        else:
            s, cut = front_back_tokens(txt, tok, MAX_INPUT - 2)
        inputs[p["id"]] = s
        n_trunc += cut
    print(f"[stats] {n_trunc}/{len(queue)} papers truncated "
          f"({n_trunc/len(queue)*100:.1f}%); mean input chars "
          f"{sum(len(v) for v in inputs.values())/len(inputs):.0f}", flush=True)

    shown = 0
    with open(args.out, "a", encoding="utf-8") as f:
        B = args.bs
        for i in range(0, len(queue), B):
            chunk = queue[i:i + B]
            enc = tok([inputs[p["id"]] for p in chunk], max_length=MAX_INPUT,
                      truncation=True, padding=True, return_tensors="pt").to(dev)
            gam = torch.zeros_like(enc["input_ids"])
            gam[:, 0] = 1
            with torch.no_grad():
                gen = model.generate(**enc, global_attention_mask=gam,
                                     max_new_tokens=GEN_MAX[args.task],
                                     num_beams=1, do_sample=False)
            dec = tok.batch_decode(gen, skip_special_tokens=True)
            for p, g in zip(chunk, dec):
                f.write(json.dumps({
                    "id": p["id"], "system": args.system,
                    "condition": args.input_mode, "venue": p["venue"],
                    "year": p["year"], "era": p["era"], "status": "success",
                    "gen_abstract": g if args.task == "abs" else "",
                    "gen_contrib": g if args.task == "contrib" else "",
                    "gen_tldr": g if args.task == "tldr" else "",
                }, ensure_ascii=False) + "\n")
                if shown < 3:
                    shown += 1
                    print(f"[example {shown}] id={p['id']} {g[:250]!r}", flush=True)
            f.flush(); os.fsync(f.fileno())
            seen = i + len(chunk)
            el = time.time() - t0
            if (i // B) % 20 == 0:
                print(f"[progress] {seen}/{len(queue)} {el:.0f}s "
                      f"ETA {(len(queue)-seen)/max(seen/max(el,1e-9),1e-9)/60:.1f} min",
                      flush=True)
    print(f"[done] {len(queue)} papers, {time.time()-t0:.0f}s -> {args.out}")

if __name__ == "__main__":
    main()
