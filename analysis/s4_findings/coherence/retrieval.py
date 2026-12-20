import argparse, csv, glob, json, os, sys, time
import numpy as np
import h5py

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R1_provenance"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.stats import clopper_pearson, SEED_NEW

LEVELS = {"abstract": (f"{SZ}/SciZoom/scripts/embeddings_parts/scizoom_full_part_*.h5",
                       "abstract"),
          "contrib": (f"{SZ}/SciZoom/scripts/embeddings_extra/scizoom_extra_part_*.h5",
                      "contributions"),
          "tldr": (f"{SZ}/SciZoom/scripts/embeddings_extra/scizoom_extra_part_*.h5",
                   "tldr")}
KS = (1, 5, 10, 20, 50)

def load(pattern, field):
    ids, vecs = [], []
    for p in sorted(glob.glob(pattern)):
        with h5py.File(p, "r") as f:
            for k in f:
                if field in f[k]:
                    ids.append(k)
                    vecs.append(np.asarray(f[k][field], dtype=np.float32))
    V = np.stack(vecs)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    print(f"  [emb] {field}: {V.shape}", flush=True)
    return {k: i for i, k in enumerate(ids)}, V

def ranks_of(Q, G, idx_q, idx_g):
    r = np.empty(len(idx_q), dtype=np.int32)
    B = 512
    for s in range(0, len(idx_q), B):
        e = min(len(idx_q), s + B)
        sims = Q[idx_q[s:e]] @ G[idx_g].T
        true = sims[np.arange(e - s), np.arange(s, e)]
        r[s:e] = (sims > true[:, None]).sum(axis=1) + 1
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery-sweep", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    src = {}
    with open(f"{SZ}/SciZoom/scizoom_text_clean.jsonl") as f:
        for line in f:
            d = json.loads(line)
            src[d["id"]] = d.get("contrib_source")
    with open(f"{SZ}/SciZoom/pre_analysis/iclr_2023_contributions.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if src.get(d["id"]) is None:
                src[d["id"]] = d["contrib_source"]

    E = {}
    for lv, (pat, fld) in LEVELS.items():
        E[lv] = load(pat, fld)

    rows = []
    for ql in LEVELS:
        for tl in LEVELS:
            if ql == tl:
                continue
            common = sorted(set(E[ql][0]) & set(E[tl][0]))
            iq = np.array([E[ql][0][k] for k in common])
            ig = np.array([E[tl][0][k] for k in common])
            r = ranks_of(E[ql][1], E[tl][1], iq, ig)
            for grp in ("ALL", "rule_validated", "llm_generated"):
                sel = (np.arange(len(common)) if grp == "ALL"
                       else np.array([j for j, k in enumerate(common)
                                      if src.get(k) == grp]))
                if not len(sel):
                    continue
                rr = r[sel]
                row = {"direction": f"{ql}->{tl}", "contrib_source": grp,
                       "n_queries": int(len(sel)), "gallery": len(common),
                       "mrr": float((1.0 / rr).mean()) * 100,
                       "median_rank": float(np.median(rr))}
                for k in KS:
                    m, lo, hi = clopper_pearson(int((rr <= k).sum()), len(sel))
                    row[f"R@{k}"] = m * 100
                    row[f"R@{k}_lo"] = lo * 100
                    row[f"R@{k}_hi"] = hi * 100
                rows.append(row)
                print(f"  [res] {row['direction']:<20}{grp:<16}n={len(sel):<7}"
                      f"gallery={len(common):<7}R@1={row['R@1']:6.2f}  "
                      f"MRR={row['mrr']:6.2f}", flush=True)
    with open(f"{OUT}/r1b_retrieval_all_directions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r1b_retrieval_all_directions.csv", flush=True)

    if a.gallery_sweep:
        print("=== gallery-size sweep, contrib->abstract and abstract->contrib ===",
              flush=True)
        sweep = []
        rng = np.random.default_rng(SEED_NEW)
        for ql, tl in (("contrib", "abstract"), ("abstract", "contrib"),
                       ("tldr", "abstract"), ("tldr", "contrib"),
                       ("contrib", "tldr"), ("abstract", "tldr")):
            common = sorted(set(E[ql][0]) & set(E[tl][0]))
            for N in (500, 1000, 2000, 5000, 10000, 20000, len(common)):
                if N > len(common):
                    continue
                reps = 5 if N < len(common) else 1
                vals = []
                for _ in range(reps):
                    pick = (np.arange(len(common)) if N == len(common)
                            else rng.choice(len(common), N, replace=False))
                    ks = [common[j] for j in pick]
                    iq = np.array([E[ql][0][k] for k in ks])
                    ig = np.array([E[tl][0][k] for k in ks])
                    r = ranks_of(E[ql][1], E[tl][1], iq, ig)
                    vals.append(float((r <= 1).mean()) * 100)
                sweep.append({"direction": f"{ql}->{tl}", "gallery": N,
                              "n_repeats": reps, "R@1_mean": float(np.mean(vals)),
                              "R@1_min": float(np.min(vals)),
                              "R@1_max": float(np.max(vals))})
                print(f"  [sweep] {ql}->{tl:<10}gallery={N:<7}"
                      f"R@1={np.mean(vals):6.2f} "
                      f"[{np.min(vals):.2f}, {np.max(vals):.2f}]", flush=True)
        with open(f"{OUT}/r1b_gallery_size_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep[0])); w.writeheader()
            w.writerows(sweep)
        print(f"[write] -> {OUT}/r1b_gallery_size_sweep.csv", flush=True)
    print(f"[done] {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
