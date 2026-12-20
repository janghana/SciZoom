import argparse, collections, csv, glob, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R5_coverage"
PREFIX_ABS = "Abstract: "
PREFIX_INTRO = "\n\nIntroduction (last paragraph): "

def split_input(gi):
    body = gi.split("\n\nExtract 2-5 key research contributions")[0]
    if PREFIX_INTRO.strip() in body:
        a, _, b = body.partition(PREFIX_INTRO)
    else:
        a, b = body, ""
    a = a[len(PREFIX_ABS):] if a.startswith(PREFIX_ABS) else a
    return a.strip(), b.strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--model", default="Bespoke-MiniCheck-7B")
    a = ap.parse_args()
    os.makedirs(f"{OUT}/scores", exist_ok=True)
    recs = []
    for pat in a.gen:
        for p in sorted(glob.glob(pat)):
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        recs.append(json.loads(line))
    print(f"[load] {len(recs)} papers", flush=True)

    jobs = []
    stats = collections.Counter()
    meta = {}
    for r in recs:
        abs_t, intro_t = split_input(r["generator_input"])
        stats["intro_empty" if not intro_t else "intro_present"] += 1
        meta[r["id"]] = {"abs_chars": len(abs_t), "intro_chars": len(intro_t),
                         "abs_words": len(abs_t.split()),
                         "intro_words": len(intro_t.split()),
                         "venue": r["venue"], "year": r["year"], "era": r["era"],
                         "split": r["split"], "leak_any": r["leak_any"]}
        au = [str(x).strip() for x in r["author_contributions"] if str(x).strip()]
        for i, c in enumerate(au):
            if abs_t:
                jobs.append(("abstract_only", r["id"], i, c, abs_t))
            if intro_t:
                jobs.append(("intro_only", r["id"], i, c, intro_t))
            full = (PREFIX_ABS + abs_t + (PREFIX_INTRO + intro_t if intro_t else "")
                    ).strip()
            jobs.append(("generator_input", r["id"], i, c, full))
    print(f"[input] {dict(stats)}", flush=True)
    print(f"[pairs] {dict(collections.Counter(j[0] for j in jobs))}", flush=True)
    with open(f"{OUT}/r5_input_lengths_{a.tag}.csv", "w", newline="") as f:
        cols = ["id", "venue", "year", "era", "split", "leak_any", "abs_chars",
                "abs_words", "intro_chars", "intro_words"]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for pid, m in sorted(meta.items()):
            w.writerow({"id": pid, **{k: m[k] for k in cols[1:]}})
    print(f"[write] -> {OUT}/r5_input_lengths_{a.tag}.csv", flush=True)

    out_path = f"{OUT}/scores/baseline_{a.tag}.csv"
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for r in csv.DictReader(f):
                done.add((r["document"], r["id"], r["item_idx"]))
        print(f"[resume] {len(done)} already scored", flush=True)
    todo = [j for j in jobs if (j[0], j[1], str(j[2])) not in done]
    todo.sort(key=lambda j: (j[0], j[1], j[2]))
    print(f"[minicheck] {len(todo)} claims to score", flush=True)
    if not todo:
        print("[done] nothing to do")
        return
    from common import minicheck_shim as mc_shim; mc_shim.install()
    from minicheck.minicheck import MiniCheck
    scorer = MiniCheck(model_name=a.model, enable_prefix_caching=True, cache_dir=None)
    print("[minicheck] loaded", flush=True)
    write_header = not os.path.exists(out_path)
    t0 = time.time()
    with open(out_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["document", "id", "item_idx", "pred_label", "support_prob"])
        for i in range(0, len(todo), a.batch):
            b = todo[i:i + a.batch]
            labels, probs, _, _ = scorer.score(docs=[x[4] for x in b],
                                               claims=[x[3] for x in b])
            for x, lab, pr in zip(b, labels, probs):
                w.writerow([x[0], x[1], x[2], lab, pr])
            f.flush(); os.fsync(f.fileno())
            seen = i + len(b)
            el = time.time() - t0
            print(f"[progress] {seen}/{len(todo)} {el:.0f}s "
                  f"{seen/max(el,1e-9):.1f} claim/s "
                  f"ETA {(len(todo)-seen)/max(seen/max(el,1e-9),1e-9)/60:.1f} min",
                  flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {out_path}")

if __name__ == "__main__":
    main()
