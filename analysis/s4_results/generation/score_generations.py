import argparse, csv, json, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

TASKS = [("abs", "gen_abstract", "abstract"),
         ("contrib", "gen_contrib", "contributions"),
         ("tldr", "gen_tldr", "tldr")]
NG = ["rouge1", "rouge2", "rougeL", "bleu", "meteor"]

def parse_wp8(rec):
    if "gen_abstract" in rec:
        return rec
    g = rec.get("generated") or ""
    try:
        s = g.find("{"); e = g.rfind("}") + 1
        d = json.loads(g[s:e]) if s != -1 and e > 0 else {}
    except Exception:
        d = {}
    rec = dict(rec)
    rec["gen_abstract"] = d.get("abstract") or ""
    rec["gen_contrib"] = d.get("contributions") or ""
    rec["gen_tldr"] = d.get("tldr") or ""
    return rec

def _work(job):
    from common.metrics import ngram_metrics
    pid, preds, refs = job
    out = {"id": pid}
    for tk, _, _ in TASKS:
        if refs[tk] in (None, "", []) or preds[tk] in (None, "", []):
            for m in NG:
                out[f"{tk}_{m}"] = ""
            continue
        r = ngram_metrics(preds[tk], refs[tk])
        for m in NG:
            out[f"{tk}_{m}"] = r[m]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--system", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from common.corpus import load_corpus, load_split
    corpus = {p["id"]: p for p in load_corpus(with_text=False)}
    split = load_split()

    recs = []
    with open(args.gen) as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(parse_wp8(json.loads(line)))
    print(f"[load] {len(recs)} generations from {args.gen}", flush=True)

    jobs = []
    meta = {}
    for r in recs:
        p = corpus.get(r["id"])
        if p is None:
            continue
        refs = {"abs": p.get("abstract"), "contrib": p.get("contributions"),
                "tldr": p.get("tldr")}
        preds = {"abs": r.get("gen_abstract"), "contrib": r.get("gen_contrib"),
                 "tldr": r.get("gen_tldr")}
        jobs.append((r["id"], preds, refs))
        meta[r["id"]] = {"system": args.system or r.get("system") or r.get("model", ""),
                         "venue": p["venue"], "year": p["year"], "era": p["era"],
                         "split": split.get(r["id"]), "contrib_source": p.get("contrib_source"),
                         "has_tldr": bool(p.get("tldr")),
                         "condition": r.get("condition", ""),
                         "status": r.get("status", "")}
    t0 = time.time()
    with Pool(args.workers) as pool:
        scored = pool.map(_work, jobs, chunksize=32)
    print(f"[ngram] {len(scored)} scored in {time.time()-t0:.0f}s", flush=True)

    bs = {}
    if args.bertscore:
        from common.metrics import bertscore_batch
        for tk, gk, rk in TASKS:
            pairs = [(r["id"], r.get(gk), corpus[r["id"]].get(rk))
                     for r in recs if r["id"] in meta]
            pairs = [(i, p, rr) for i, p, rr in pairs if p and rr]
            if not pairs:
                continue
            t1 = time.time()
            f1 = bertscore_batch([p for _, p, _ in pairs], [rr for _, _, rr in pairs],
                                 device=args.device)
            for (i, _, _), v in zip(pairs, f1):
                bs.setdefault(i, {})[tk] = v
            print(f"[bertscore] {tk}: {len(pairs)} pairs in {time.time()-t1:.0f}s", flush=True)

    cols = ["id", "system", "condition", "venue", "year", "era", "split",
            "contrib_source", "has_tldr", "status"] + \
           [f"{tk}_{m}" for tk, _, _ in TASKS for m in NG + ["bertscore"]]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in scored:
            row = {**meta[s["id"]], **s}
            for tk, _, _ in TASKS:
                row[f"{tk}_bertscore"] = bs.get(s["id"], {}).get(tk, "")
            w.writerow({k: row.get(k, "") for k in cols})
    print(f"[done] -> {args.out}")

if __name__ == "__main__":
    main()
