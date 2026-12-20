import collections, csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import clopper_pearson, kappa, gwet_ac1, observed_agreement

SZ = os.environ.get("SCIZOOM_ROOT", ".")
V1 = f"{SZ}/NAACL2026/v1"
OUT = f"{SZ}/ACL_rebuttal_Oct/R2_human_eval"
os.makedirs(OUT, exist_ok=True)
LABELS = ["S", "P", "U"]

def main():
    hs = json.load(open(f"{SZ}/human_eval_50_samples.json"))
    order = [h["id"] for h in hs]
    print(f"[load] {len(hs)} sampled papers, "
          f"{sum(len(h['contributions']) for h in hs)} contribution items", flush=True)

    per_paper = {}
    item = collections.defaultdict(dict)
    for ann in ("A", "B"):
        recs = []
        for part in ("0_24", "25_49"):
            recs += json.load(open(f"{SZ}/annotator_{ann}_{part}.json"))
        per_paper[ann] = {r["idx"]: r for r in recs}
        for r in recs:
            pid = order[r["idx"]]
            for i, lab in enumerate(r["per_contrib"]):
                item[(pid, str(i))][ann] = lab
        print(f"[load] annotator {ann}: {len(recs)} papers, "
              f"{sum(len(r['per_contrib']) for r in recs)} items", flush=True)

    keys = sorted(k for k, v in item.items() if "A" in v and "B" in v)
    a = [item[k]["A"] for k in keys]
    b = [item[k]["B"] for k in keys]
    print(f"[items] {len(keys)} items rated by both annotators", flush=True)

    pa = [per_paper["A"][i]["overall"] for i in sorted(per_paper["A"])]
    pb = [per_paper["B"][i]["overall"] for i in sorted(per_paper["B"])]

    rows = []

    def prop(name, k, n, unit):
        m, lo, hi = clopper_pearson(k, n)
        rows.append({"quantity": name, "unit": unit, "k": k, "n": n,
                     "estimate": m, "ci_lo": lo, "ci_hi": hi,
                     "method": "Clopper-Pearson exact 95%"})
        print(f"  {name:<52}{k:>5}/{n:<6}{m*100:7.2f}% "
              f"[{lo*100:.2f}, {hi*100:.2f}]", flush=True)

    print("\n=== item-level proportions ===", flush=True)
    for ann, lst in (("A", a), ("B", b)):
        prop(f"Unsupported, annotator {ann}", sum(1 for x in lst if x == "U"),
             len(lst), "item")
        prop(f"Supported, annotator {ann}", sum(1 for x in lst if x == "S"),
             len(lst), "item")
        prop(f"Partially supported, annotator {ann}",
             sum(1 for x in lst if x == "P"), len(lst), "item")
    prop("Unsupported, both annotators pooled",
         sum(1 for x in a + b if x == "U"), 2 * len(a), "annotator-item")
    prop("Supported, both annotators pooled",
         sum(1 for x in a + b if x == "S"), 2 * len(a), "annotator-item")
    prop("Unsupported by either annotator",
         sum(1 for x, y in zip(a, b) if "U" in (x, y)), len(a), "item")
    prop("Supported by both annotators",
         sum(1 for x, y in zip(a, b) if x == y == "S"), len(a), "item")

    print("\n=== paper-level proportions (worst item rule) ===", flush=True)
    for ann, lst in (("A", pa), ("B", pb)):
        prop(f"papers with any Unsupported item, annotator {ann}",
             sum(1 for x in lst if x == "U"), len(lst), "paper")
        prop(f"papers with all items Supported, annotator {ann}",
             sum(1 for x in lst if x == "S"), len(lst), "paper")
    prop("papers with any Unsupported item, either annotator",
         sum(1 for x, y in zip(pa, pb) if "U" in (x, y)), len(pa), "paper")

    with open(f"{OUT}/r2a_proportions_ci.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n[write] -> {OUT}/r2a_proportions_ci.csv", flush=True)

    ag = []
    for unit, x, y in (("item", a, b), ("paper", pa, pb)):
        ag.append({"unit": unit, "n": len(x),
                   "observed_agreement": observed_agreement(x, y),
                   "cohen_kappa": kappa(x, y, LABELS),
                   "linear_weighted_kappa": kappa(x, y, LABELS, weights="linear"),
                   "gwet_ac1": gwet_ac1(x, y, LABELS),
                   "pct_S_A": sum(1 for v in x if v == "S") / len(x),
                   "pct_S_B": sum(1 for v in y if v == "S") / len(y)})
        print(f"\n=== agreement, {unit} level (n={len(x)}) ===")
        for k, v in ag[-1].items():
            if k not in ("unit", "n"):
                print(f"  {k:<28}{v:.4f}")
    with open(f"{OUT}/r2a_agreement.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ag[0])); w.writeheader(); w.writerows(ag)

    with open(f"{OUT}/r2a_cross_tables.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit", "A_label", "B_label", "n"])
        for unit, x, y in (("item", a, b), ("paper", pa, pb)):
            c = collections.Counter(zip(x, y))
            for la in LABELS:
                for lb in LABELS:
                    w.writerow([unit, la, lb, c[(la, lb)]])
    print(f"[write] -> {OUT}/r2a_agreement.csv, r2a_cross_tables.csv", flush=True)

    contribs = {h["id"]: h["contributions"] for h in hs}
    titles = {h["id"]: h["title"] for h in hs}
    mc = {}
    with open(f"{V1}/11_target_verification/minicheck_doca_all.csv") as f:
        for r in csv.DictReader(f):
            mc[(r["id"], r["item_idx"])] = (int(float(r["pred_label"])),
                                            float(r["support_prob"]))
    n_mc_unsup = sum(1 for k in keys if k in mc and mc[k][0] == 0)
    print(f"\n[minicheck] {n_mc_unsup} of the {len(keys)} human-rated items are called "
          f"unsupported by Bespoke-MiniCheck-7B", flush=True)

    def item_row(k):
        pid, i = k
        idx = order.index(pid)
        return {"paper_id": pid, "title": titles[pid], "item_idx": int(i),
                "item_text": contribs[pid][int(i)] if int(i) < len(contribs[pid]) else "",
                "label_A": item[k].get("A", ""), "label_B": item[k].get("B", ""),
                "paper_overall_A": per_paper["A"][idx]["overall"],
                "paper_overall_B": per_paper["B"][idx]["overall"],
                "memo_A": per_paper["A"][idx].get("reason", ""),
                "memo_B": per_paper["B"][idx].get("reason", ""),
                "minicheck_label": mc.get(k, ("", ""))[0],
                "minicheck_support_prob": mc.get(k, ("", ""))[1]}

    partial = [item_row(k) for k in keys
               if "P" in (item[k].get("A"), item[k].get("B"))]
    mcun = [item_row(k) for k in keys if k in mc and mc[k][0] == 0]
    for name, rs in (("r2a_partially_supported_items.csv", partial),
                     ("r2a_minicheck_unsupported_items.csv", mcun)):
        with open(f"{OUT}/{name}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(item_row(keys[0]))); w.writeheader()
            w.writerows(rs)
        print(f"[write] {len(rs)} rows -> {OUT}/{name}", flush=True)

    proc = {
        "script": "SciZoom/human_eval_sample.py",
        "population": "every record of SciZoom/recent/scizoom_contributions.jsonl whose "
                      "contrib_source == 'llm_generated'",
        "population_size_printed_by_the_script": 34174,
        "population_size_after_the_contrib_source_repair": 32344,
        "note_on_the_population": "the script ran before the ICLR-2023 contrib_source "
                                  "repair, so its population count differs from the "
                                  "corrected 32,344",
        "sample_size": 50,
        "seed": 42,
        "sampler": "random.sample(llm_contribs, 50) -- simple random sample without "
                   "replacement",
        "stratification": "none: not by venue, year, era or item count",
        "exclusions": "none at sampling time",
        "material_shown_to_the_annotators": "title, abstract, contributions, and "
                                            "full_text[:10000] as full_text_preview",
        "rating_scale": "3 points per contribution item: S = Supported, "
                        "P = Partially supported, U = Unsupported",
        "paper_level_rule": "worst rating among the paper's items",
        "annotators": "2, both from the authors' group",
        "blinding": "none in this round",
        "items_rated": len(keys),
    }
    json.dump(proc, open(f"{OUT}/r2a_sampling_procedure.json", "w"), indent=2)
    print(f"[write] -> {OUT}/r2a_sampling_procedure.json")
    print("[done]")

if __name__ == "__main__":
    main()
