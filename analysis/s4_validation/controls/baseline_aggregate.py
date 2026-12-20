import collections, csv, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import clopper_pearson, mean_ci

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R5_coverage"

def main():
    base = collections.defaultdict(dict)
    for p in sorted(glob.glob(f"{OUT}/scores/baseline_*.csv")):
        with open(p) as f:
            for r in csv.DictReader(f):
                base[(r["document"], r["id"])][int(r["item_idx"])] = \
                    int(float(r["pred_label"]))
    cov = collections.defaultdict(dict)
    for p in sorted(glob.glob(f"{OUT}/scores/minicheck_*.csv")):
        tag = os.path.basename(p).replace("minicheck_", "")[:-4]
        arm = ("arm2" if tag.startswith("intromask")
               else "27b" if tag.startswith("27b") else "arm1")
        with open(p) as f:
            for r in csv.DictReader(f):
                if r["pairing"] != "coverage":
                    continue
                cov[(arm, r["id"])][int(r["item_idx"])] = int(float(r["pred_label"]))
    meta = {}
    for p in sorted(glob.glob(f"{OUT}/r5_input_lengths_*.csv")):
        with open(p) as f:
            for r in csv.DictReader(f):
                meta[r["id"]] = r
    print(f"[load] baseline keys {len(base)}, coverage keys {len(cov)}, "
          f"meta {len(meta)}", flush=True)

    DOCS = [("abstract_only", "(i) the abstract alone"),
            ("intro_only", "(ii) the masked last intro paragraph alone"),
            ("generator_input", "(iii) the whole Stage-3 generator input")]
    ARMS = [("arm1", "R5-arm1 generated list (document-masked)"),
            ("arm2", "R5-arm2 generated list (intro-masked)"),
            ("27b", "R5-27B generated list (Qwen3.5-27B)")]
    rows = []

    def block(name, label, getter, pop):
        tot = sup = 0
        per_paper, full = [], []
        for pid in pop:
            m = getter(pid)
            if not m:
                continue
            tot += len(m); sup += sum(m.values())
            per_paper.append(sum(m.values()) / len(m))
            full.append(1 if all(m.values()) else 0)
        if not tot:
            return
        m1, l1, h1 = clopper_pearson(sup, tot)
        m2, l2, h2 = clopper_pearson(sum(full), len(full))
        pm, plo, phi, _ = mean_ci(per_paper)
        rows.append({"kind": name, "what": label, "n_papers": len(per_paper),
                     "n_items": tot, "item_rate": m1, "item_lo": l1, "item_hi": h1,
                     "paper_mean": pm, "paper_lo": plo, "paper_hi": phi,
                     "papers_fully_covered": m2, "full_lo": l2, "full_hi": h2})
        print(f"  {name:<10}{label:<48}n={len(per_paper):<7}items={tot:<7}"
              f"item={m1*100:6.2f}% [{l1*100:.2f}, {h1*100:.2f}]  "
              f"full={m2*100:5.2f}%", flush=True)

    allpop = sorted({k[1] for k in base})
    testpop = sorted(p for p in allpop if meta.get(p, {}).get("split") == "test")
    for pop, popname in ((allpop, "all 12,602 author-written papers"),
                         (testpop, "test split, 1,222 author-written papers")):
        print(f"=== {popname} ===", flush=True)
        for d, lab in DOCS:
            block("ceiling", f"{lab} — {popname}",
                  lambda pid, d=d: base.get((d, pid)), pop)
        for arm, lab in ARMS:
            block("measured", f"{lab} — {popname}",
                  lambda pid, arm=arm: cov.get((arm, pid)), pop)
    with open(f"{OUT}/r5_ceiling_vs_measured.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r5_ceiling_vs_measured.csv", flush=True)

    out = {}
    for arm, lab in ARMS:
        xt = collections.Counter()
        for (d, pid), m in base.items():
            if d != "generator_input":
                continue
            g = cov.get((arm, pid))
            if not g:
                continue
            for i, l0 in m.items():
                if i in g:
                    xt[(l0, g[i])] += 1
        tot = sum(xt.values())
        if not tot:
            continue
        cond = (xt[(1, 1)] / (xt[(1, 1)] + xt[(1, 0)])
                if (xt[(1, 1)] + xt[(1, 0)]) else float("nan"))
        out[arm] = {"n_items": tot,
                    **{f"input={a},list={b}": xt[(a, b)]
                       for a in (0, 1) for b in (0, 1)},
                    **{f"share_input={a},list={b}": xt[(a, b)] / tot
                       for a in (0, 1) for b in (0, 1)},
                    "coverage_conditional_on_input_containing_it": cond}
        print(f"=== {lab}: items by (input entails, list entails), n={tot} ===",
              flush=True)
        for a in (0, 1):
            for b in (0, 1):
                print(f"  input={a} list={b}  {xt[(a,b)]:>7}  "
                      f"{xt[(a,b)]/tot*100:5.2f}%", flush=True)
        print(f"  coverage conditional on the input containing the item: "
              f"{cond*100:.2f}%", flush=True)
    json.dump(out, open(f"{OUT}/r5_ceiling_crosstab.json", "w"), indent=2)

if __name__ == "__main__":
    main()
