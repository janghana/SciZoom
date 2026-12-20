import argparse, collections, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R8_hierarchy"
LEVELS = ("abstract", "contrib", "tldr")

def units(p, level):
    from nltk.tokenize import sent_tokenize
    if level == "abstract":
        return [s.strip() for s in sent_tokenize(p.get("abstract") or "")
                if len(s.strip()) > 10]
    if level == "tldr":
        return [s.strip() for s in sent_tokenize(p.get("tldr") or "")
                if len(s.strip()) > 10]
    return [str(x).strip() for x in (p.get("contributions") or [])
            if len(str(x).strip()) > 10]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["author", "llm"])
    ap.add_argument("--population", default="test", choices=["test", "rest", "all"])
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--model", default="Bespoke-MiniCheck-7B")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(f"{OUT}/scores", exist_ok=True)
    os.makedirs(f"{OUT}/units", exist_ok=True)

    from common.corpus import load_corpus, load_split
    t0 = time.time()
    corpus = load_corpus(with_text=False)
    split = load_split()
    src = "rule_validated" if a.arm == "author" else "llm_generated"
    pool = [p for p in corpus if p.get("contrib_source") == src and p.get("tldr")
            and p.get("abstract") and p.get("contributions")]
    pool.sort(key=lambda p: p["id"])
    print(f"[pool] arm={a.arm}: {len(pool)} papers with all three targets", flush=True)
    if a.population == "test":
        pool = [p for p in pool if split.get(p["id"]) == "test"]
    elif a.population == "rest":
        pool = [p for p in pool if split.get(p["id"]) != "test"]
    print(f"[pool] population={a.population}: {len(pool)} papers", flush=True)
    if a.limit:
        pool = pool[: a.limit]

    tag = f"{a.arm}_{a.population}"
    unit_path = f"{OUT}/units/units_{tag}.jsonl"
    jobs = []
    nu = collections.Counter()
    with open(unit_path, "w") as uf:
        for p in pool:
            U = {lv: units(p, lv) for lv in LEVELS}
            for lv in LEVELS:
                nu[lv] += len(U[lv])
            uf.write(json.dumps({"id": p["id"], "venue": p["venue"],
                                 "year": p["year"], "era": p["era"],
                                 "split": split.get(p["id"], ""),
                                 "units": U}, ensure_ascii=False) + "\n")
            for doc_lv in LEVELS:
                doc = " ".join(U[doc_lv])
                if not doc:
                    continue
                for cl_lv in LEVELS:
                    if cl_lv == doc_lv:
                        continue
                    for i, c in enumerate(U[cl_lv]):
                        jobs.append((f"{doc_lv}->{cl_lv}", p["id"], i, c, doc))
    print(f"[units] {dict(nu)}; {len(jobs)} claims over 6 directions", flush=True)
    for j in jobs[:3]:
        print(f"[example] {j[0]} claim={j[3][:120]!r} doc_chars={len(j[4])}", flush=True)

    out_path = f"{OUT}/scores/minicheck_{tag}.csv"
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for r in csv.DictReader(f):
                done.add((r["direction"], r["id"], r["unit_idx"]))
        print(f"[resume] {len(done)} already scored", flush=True)
    todo = [j for j in jobs if (j[0], j[1], str(j[2])) not in done]
    todo.sort(key=lambda j: (j[0], j[1], j[2]))
    print(f"[minicheck] {len(todo)} to score", flush=True)
    if not todo:
        print("[done] nothing to do")
        return
    from common import minicheck_shim as mc_shim; mc_shim.install()
    from minicheck.minicheck import MiniCheck
    scorer = MiniCheck(model_name=a.model, enable_prefix_caching=True, cache_dir=None)
    print("[minicheck] loaded", flush=True)
    write_header = not os.path.exists(out_path)
    t1 = time.time()
    with open(out_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["direction", "id", "unit_idx", "pred_label", "support_prob"])
        for i in range(0, len(todo), a.batch):
            b = todo[i:i + a.batch]
            labels, probs, _, _ = scorer.score(docs=[x[4] for x in b],
                                               claims=[x[3] for x in b])
            for x, lab, pr in zip(b, labels, probs):
                w.writerow([x[0], x[1], x[2], lab, pr])
            f.flush(); os.fsync(f.fileno())
            seen = i + len(b)
            el = time.time() - t1
            print(f"[progress] {seen}/{len(todo)} {el:.0f}s "
                  f"{seen/max(el,1e-9):.1f} claim/s "
                  f"ETA {(len(todo)-seen)/max(seen/max(el,1e-9),1e-9)/60:.1f} min",
                  flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {out_path}")

if __name__ == "__main__":
    main()
