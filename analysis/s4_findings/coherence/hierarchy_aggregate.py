import collections, csv, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import clopper_pearson, mean_ci

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R8_hierarchy"
LEVELS = ("abstract", "contrib", "tldr")

def main():
    units = {}
    for p in sorted(glob.glob(f"{OUT}/units/units_*.jsonl")):
        arm = os.path.basename(p).replace("units_", "").replace(".jsonl", "")
        with open(p) as f:
            for line in f:
                d = json.loads(line)
                units[(arm, d["id"])] = d
    print(f"[load] {len(units)} (arm, paper) unit records", flush=True)

    sc = collections.defaultdict(dict)
    for p in sorted(glob.glob(f"{OUT}/scores/minicheck_*.csv")):
        arm = os.path.basename(p).replace("minicheck_", "").replace(".csv", "")
        with open(p) as f:
            for r in csv.DictReader(f):
                sc[(arm, r["direction"], r["id"])][int(r["unit_idx"])] = \
                    int(float(r["pred_label"]))
    print(f"[load] scores for {len(sc)} (arm, direction, paper) keys", flush=True)

    arms = sorted({k[0] for k in units})
    rows = []
    for arm in arms:
        ids = [k[1] for k in units if k[0] == arm]
        for doc_lv in LEVELS:
            for cl_lv in LEVELS:
                if doc_lv == cl_lv:
                    continue
                d = f"{doc_lv}->{cl_lv}"
                tot = sup = 0
                per_paper = []
                for pid in ids:
                    m = sc.get((arm, d, pid), {})
                    if not m:
                        continue
                    tot += len(m); sup += sum(m.values())
                    per_paper.append(sum(m.values()) / len(m))
                if not tot:
                    continue
                r, lo, hi = clopper_pearson(sup, tot)
                pm, plo, phi, npap = mean_ci(per_paper)
                rows.append({"arm": arm, "direction": d, "document": doc_lv,
                             "claim": cl_lv, "n_papers": npap, "n_units": tot,
                             "entailed": sup, "unit_rate": r,
                             "unit_lo": lo, "unit_hi": hi,
                             "paper_mean": pm, "paper_lo": plo, "paper_hi": phi})
                print(f"  {arm:<14}{d:<22}n_units={tot:<7}"
                      f"entailed={r*100:6.2f}% [{lo*100:.2f}, {hi*100:.2f}]",
                      flush=True)
    with open(f"{OUT}/r8_matrix.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r8_matrix.csv", flush=True)

    orphan_rows = []
    examples = []
    for arm in arms:
        ids = [k[1] for k in units if k[0] == arm]
        for cl_lv in LEVELS:
            others = [l for l in LEVELS if l != cl_lv]
            n = k0 = 0
            for pid in ids:
                u = units[(arm, pid)]["units"][cl_lv]
                a = sc.get((arm, f"{others[0]}->{cl_lv}", pid), {})
                b = sc.get((arm, f"{others[1]}->{cl_lv}", pid), {})
                if not a and not b:
                    continue
                for i in range(len(u)):
                    la, lb = a.get(i), b.get(i)
                    if la is None and lb is None:
                        continue
                    n += 1
                    if not (la or 0) and not (lb or 0):
                        k0 += 1
                        if len(examples) < 4000:
                            examples.append({
                                "arm": arm, "level": cl_lv, "id": pid,
                                "unit_idx": i, "unit": u[i],
                                "venue": units[(arm, pid)]["venue"],
                                "era": units[(arm, pid)]["era"],
                                "split": units[(arm, pid)]["split"]})
            if n:
                m, lo, hi = clopper_pearson(k0, n)
                orphan_rows.append({"arm": arm, "level": cl_lv, "n_units": n,
                                    "n_in_neither": k0, "rate": m,
                                    "ci_lo": lo, "ci_hi": hi})
                print(f"  {arm:<14}{cl_lv:<10}units in neither other level: "
                      f"{k0}/{n} = {m*100:.2f}% [{lo*100:.2f}, {hi*100:.2f}]",
                      flush=True)
    with open(f"{OUT}/r8_units_in_neither.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(orphan_rows[0])); w.writeheader()
        w.writerows(orphan_rows)
    random.Random(20261125).shuffle(examples)
    with open(f"{OUT}/r8_examples_in_neither.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(examples[0])); w.writeheader()
        w.writerows(examples)
    print(f"[write] -> r8_units_in_neither.csv, r8_examples_in_neither.csv "
          f"({len(examples)} examples, seed-20261125 random order)", flush=True)

if __name__ == "__main__":
    main()
