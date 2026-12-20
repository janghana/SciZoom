import argparse, collections, csv, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import clopper_pearson, mean_ci, unpaired_delta_ci

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R5_coverage"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="document", choices=["document", "intro"])
    a = ap.parse_args()
    GEN = f"{OUT}/gen/masked_regen_*.jsonl" if a.arm == "document" \
        else f"{OUT}/gen_intromask/intromask_*.jsonl"
    SCORE = f"{OUT}/scores/minicheck_[tr]*.csv" if a.arm == "document" \
        else f"{OUT}/scores/minicheck_intromask_*.csv"
    NLI = f"{OUT}/scores/nli_coverage_[tr]*.csv" if a.arm == "document" \
        else f"{OUT}/scores/nli_coverage_intromask_*.csv"
    SUF = "" if a.arm == "document" else "_intromask"
    recs = {}
    for p in sorted(glob.glob(GEN)):
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    recs[d["id"]] = d
    print(f"[load] {len(recs)} papers", flush=True)
    mc = collections.defaultdict(dict)
    for p in sorted(glob.glob(SCORE)):
        with open(p) as f:
            for r in csv.DictReader(f):
                mc[(r["pairing"], r["id"])][int(r["item_idx"])] = int(float(r["pred_label"]))
    print(f"[load] minicheck rows for {len(mc)} (pairing, paper) keys", flush=True)
    nli = collections.defaultdict(dict)
    for p in sorted(glob.glob(NLI)):
        with open(p) as f:
            for r in csv.DictReader(f):
                nli[r["id"]][int(r["item_idx"])] = r["label"]
    print(f"[load] NLI rows for {len(nli)} papers", flush=True)

    rows = []
    per_paper = []
    for pid, d in recs.items():
        n_au = len([x for x in d["author_contributions"] if str(x).strip()])
        n_ge = len([x for x in d["gen_contributions"] if str(x).strip()])
        cov = mc.get(("coverage", pid), {})
        rev = mc.get(("reverse", pid), {})
        inp = mc.get(("input_support", pid), {})
        nl = nli.get(pid, {})
        per_paper.append({
            "id": pid, "venue": d["venue"], "year": d["year"], "era": d["era"],
            "split": d["split"], "leak_any": d["leak_any"],
            "mask_status": d["mask_status"], "intro_found": d["intro_found"],
            "intro_found_original": d.get("intro_found_original", ""),
            "whitespace_collapsed": d.get("whitespace_collapsed", ""),
            "n_author_items": n_au, "n_gen_items": n_ge,
            "n_cov_scored": len(cov), "n_cov_supported": sum(cov.values()),
            "cov_rate": (sum(cov.values()) / len(cov)) if cov else "",
            "all_covered": int(bool(cov) and all(cov.values())),
            "n_missing": (len(cov) - sum(cov.values())) if cov else "",
            "n_rev_scored": len(rev), "n_rev_supported": sum(rev.values()),
            "rev_rate": (sum(rev.values()) / len(rev)) if rev else "",
            "n_inp_scored": len(inp), "n_inp_supported": sum(inp.values()),
            "inp_rate": (sum(inp.values()) / len(inp)) if inp else "",
            "n_nli_scored": len(nl),
            "n_nli_entail": sum(1 for v in nl.values() if v == "ENTAILMENT"),
            "nli_cov_rate": (sum(1 for v in nl.values() if v == "ENTAILMENT") / len(nl))
                            if nl else "",
        })
    with open(f"{OUT}/r5_per_paper{SUF}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_paper[0])); w.writeheader()
        w.writerows(per_paper)
    print(f"[write] {len(per_paper)} rows -> {OUT}/r5_per_paper.csv", flush=True)

    def block(name, sel, pop):
        g = [r for r in per_paper if sel(r)]
        g = [r for r in g if r["n_cov_scored"]]
        if not g:
            return
        row = {"population": pop, "group": name, "n_papers": len(g)}
        for tag, sc, su, pcol in (
                ("coverage", "n_cov_scored", "n_cov_supported", "cov_rate"),
                ("reverse", "n_rev_scored", "n_rev_supported", "rev_rate"),
                ("input_support", "n_inp_scored", "n_inp_supported", "inp_rate"),
                ("nli_coverage", "n_nli_scored", "n_nli_entail", "nli_cov_rate")):
            tot = sum(r[sc] for r in g); sup = sum(r[su] for r in g)
            if not tot:
                continue
            m, lo, hi = clopper_pearson(sup, tot)
            row[f"{tag}_items"] = tot
            row[f"{tag}_item_rate"] = m
            row[f"{tag}_lo"] = lo; row[f"{tag}_hi"] = hi
            pr = [r[pcol] for r in g if r[pcol] != ""]
            if pr:
                mm, mlo, mhi, _ = mean_ci(pr)
                row[f"{tag}_paper_mean"] = mm
                row[f"{tag}_paper_lo"] = mlo; row[f"{tag}_paper_hi"] = mhi
        k = sum(r["all_covered"] for r in g)
        m, lo, hi = clopper_pearson(k, len(g))
        row["papers_fully_covered"] = m
        row["papers_fully_covered_lo"] = lo
        row["papers_fully_covered_hi"] = hi
        miss = [r["n_missing"] for r in g if r["n_missing"] != ""]
        row["missing_items_per_paper_mean"] = float(np.mean(miss))
        for q in (0, 1, 2, 3):
            row[f"pct_papers_missing_{q}"] = float(np.mean([x == q for x in miss]) * 100)
        row["pct_papers_missing_4plus"] = float(np.mean([x >= 4 for x in miss]) * 100)
        row["n_author_items_mean"] = float(np.mean([r["n_author_items"] for r in g]))
        row["n_gen_items_mean"] = float(np.mean([r["n_gen_items"] for r in g]))
        row["pct_leak_any"] = float(np.mean([r["leak_any"] for r in g]) * 100)
        row["pct_intro_found_after_masking"] = float(
            np.mean([bool(r["intro_found"]) for r in g]) * 100)
        row["pct_intro_found_original"] = float(
            np.mean([bool(r["intro_found_original"]) for r in g]) * 100)
        row["pct_whitespace_collapsed"] = float(
            np.mean([bool(r["whitespace_collapsed"]) for r in g]) * 100)
        rows.append(row)
        print(f"  {pop:<14}{name:<22}n={len(g):<6}cov_item="
              f"{row.get('coverage_item_rate', float('nan'))*100:5.2f}%  "
              f"full={row['papers_fully_covered']*100:5.2f}%  "
              f"rev={row.get('reverse_item_rate', float('nan'))*100:5.2f}%  "
              f"inp={row.get('input_support_item_rate', float('nan'))*100:5.2f}%",
              flush=True)

    print("=== all papers ===", flush=True)
    block("all", lambda r: True, "all")
    block("all", lambda r: not r["leak_any"], "leak_excluded")
    print("=== test split ===", flush=True)
    block("all", lambda r: r["split"] == "test", "test")
    block("all", lambda r: r["split"] == "test" and not r["leak_any"],
          "test_leak_excluded")
    print("=== venue x era ===", flush=True)
    for v in ("NeurIPS", "ICLR", "ICML", "EMNLP"):
        block(v, lambda r, v=v: r["venue"] == v, "all")
        for e in ("pre", "post"):
            block(f"{v}_{e}", lambda r, v=v, e=e: r["venue"] == v and r["era"] == e,
                  "all")
    for e in ("pre", "post"):
        block(f"era_{e}", lambda r, e=e: r["era"] == e, "all")

    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(f"{OUT}/r5_summary{SUF}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r5_summary.csv", flush=True)

    miss_rows = []
    for pid, d in recs.items():
        cov = mc.get(("coverage", pid), {})
        au = [str(x) for x in d["author_contributions"] if str(x).strip()]
        for i, lab in sorted(cov.items()):
            if lab == 0 and i < len(au):
                miss_rows.append({"id": pid, "venue": d["venue"], "year": d["year"],
                                  "era": d["era"], "split": d["split"],
                                  "author_item_idx": i, "author_item": au[i],
                                  "generated_list": " || ".join(
                                      str(x) for x in d["gen_contributions"]),
                                  "leak_any": d["leak_any"]})
    import random
    random.Random(20261125).shuffle(miss_rows)
    with open(f"{OUT}/r5_missing_author_items{SUF}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(miss_rows[0])); w.writeheader()
        w.writerows(miss_rows)
    print(f"[write] {len(miss_rows)} rows -> {OUT}/r5_missing_author_items.csv "
          f"(seed-20261125 random order)", flush=True)

if __name__ == "__main__":
    main()
