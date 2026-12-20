import argparse, csv, glob, json, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R5_coverage"

def _work(job):
    from common.metrics import ngram_metrics
    pid, pred, ref = job
    r = ngram_metrics(pred, ref)
    return pid, r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="document", choices=["document", "intro"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    pat = (f"{OUT}/gen/masked_regen_*.jsonl" if a.arm == "document"
           else f"{OUT}/gen_intromask/intromask_*.jsonl")
    suf = "" if a.arm == "document" else "_intromask"
    recs = []
    for p in sorted(glob.glob(pat)):
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    print(f"[load] {len(recs)} papers from {pat}", flush=True)
    jobs, meta = [], {}
    for r in recs:
        au = " ".join(str(x) for x in r["author_contributions"] if str(x).strip())
        ge = " ".join(str(x) for x in r["gen_contributions"] if str(x).strip())
        if not au or not ge:
            continue
        jobs.append((r["id"], ge, au))
        meta[r["id"]] = {"venue": r["venue"], "year": r["year"], "era": r["era"],
                         "split": r["split"], "leak_any": r["leak_any"],
                         "n_author_items": len([x for x in r["author_contributions"]
                                                if str(x).strip()]),
                         "n_gen_items": len([x for x in r["gen_contributions"]
                                             if str(x).strip()]),
                         "author_words": len(au.split()),
                         "gen_words": len(ge.split())}
    t0 = time.time()
    with Pool(a.workers) as pool:
        scored = pool.map(_work, jobs, chunksize=32)
    print(f"[ngram] {len(scored)} scored in {time.time()-t0:.0f}s", flush=True)
    from common.metrics import bertscore_batch
    t1 = time.time()
    bs = bertscore_batch([j[1] for j in jobs], [j[2] for j in jobs], device=a.device)
    print(f"[bertscore] {len(bs)} pairs in {time.time()-t1:.0f}s", flush=True)
    bsd = {j[0]: v for j, v in zip(jobs, bs)}
    cols = ["id", "venue", "year", "era", "split", "leak_any", "n_author_items",
            "n_gen_items", "author_words", "gen_words", "rouge1", "rouge2", "rougeL",
            "bleu", "meteor", "bertscore"]
    rows = []
    for pid, r in scored:
        rows.append({**{"id": pid}, **meta[pid],
                     **{k: r[k] for k in ("rouge1", "rouge2", "rougeL", "bleu",
                                          "meteor")},
                     "bertscore": bsd.get(pid, "")})
    with open(f"{OUT}/r5_listsim{suf}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
    print(f"[write] {len(rows)} rows -> {OUT}/r5_listsim{suf}.csv", flush=True)
    from common.stats import mean_ci
    summ = []
    for name, sel in (("all", lambda r: True),
                      ("leak_excluded", lambda r: not r["leak_any"]),
                      ("test", lambda r: r["split"] == "test")):
        g = [r for r in rows if sel(r)]
        if not g:
            continue
        row = {"group": name, "n": len(g)}
        for k in ("rougeL", "bertscore", "n_author_items", "n_gen_items",
                  "author_words", "gen_words"):
            v = [float(r[k]) for r in g if r[k] != ""]
            m, lo, hi, n = mean_ci(v)
            row[k] = m; row[f"{k}_lo"] = lo; row[f"{k}_hi"] = hi
        summ.append(row)
        print(f"  {name:<16}n={len(g):<6}R-L={row['rougeL']*100:5.2f} "
              f"[{row['rougeL_lo']*100:.2f}, {row['rougeL_hi']*100:.2f}]  "
              f"BSc={row['bertscore']*100:5.2f}  items {row['n_author_items']:.2f} "
              f"author vs {row['n_gen_items']:.2f} generated", flush=True)
    with open(f"{OUT}/r5_listsim_summary{suf}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)

if __name__ == "__main__":
    main()
