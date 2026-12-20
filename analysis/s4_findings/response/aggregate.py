import collections, csv, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import clopper_pearson, mean_ci, paired_delta_ci, SEED_NEW

SZ = os.environ.get("SCIZOOM_ROOT", ".")
W = f"{SZ}/ACL_rebuttal_Oct"
D = f"{W}/R10_strong_model"
CONDS = ["i_published_input", "ii_abstract_only", "iii_body", "iv_body_masked"]
TASKS = ["abs", "contrib", "tldr"]

def main():

    rows = []
    for c in CONDS:
        p = f"{D}/analysis/minicheck_outputs_{c}.csv"
        if not os.path.exists(p):
            continue
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in csv.DictReader(open(p)):
            by[r["task"]][r["id"]].append(int(r["pred_label"]))
        for task in TASKS:
            papers = by.get(task)
            if not papers:
                continue
            sent = [v for vs in papers.values() for v in vs]
            full = [1 if all(vs) else 0 for vs in papers.values()]
            m1, l1, h1 = clopper_pearson(sum(sent), len(sent))
            m2, l2, h2 = clopper_pearson(sum(full), len(full))
            rows.append({"condition": c, "task": task, "n_papers": len(papers),
                         "n_sentences": len(sent), "sentence_support": m1,
                         "sent_lo": l1, "sent_hi": h1,
                         "papers_all_supported": m2, "paper_lo": l2, "paper_hi": h2})
            print(f"  {c:<20}{task:<8}n_pap={len(papers):<6}n_sent={len(sent):<7}"
                  f"sent={m1*100:6.2f}% [{l1*100:.2f}, {h1*100:.2f}]  "
                  f"paper_all={m2*100:6.2f}%", flush=True)
    with open(f"{D}/analysis/r10_output_support.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> r10_output_support.csv", flush=True)

    sup = {}
    for c in CONDS:
        p = f"{D}/analysis/minicheck_outputs_{c}.csv"
        if not os.path.exists(p):
            continue
        d = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in csv.DictReader(open(p)):
            d[r["task"]][r["id"]].append(int(r["pred_label"]))
        sup[c] = d
    drows = []
    for a, b in (("iii_body", "ii_abstract_only"),
                 ("i_published_input", "ii_abstract_only"),
                 ("iii_body", "i_published_input")):
        for task in TASKS:
            da, db = sup.get(a, {}).get(task, {}), sup.get(b, {}).get(task, {})
            common = sorted(set(da) & set(db))
            if len(common) < 50:
                continue
            va = [np.mean(da[i]) for i in common]
            vb = [np.mean(db[i]) for i in common]
            d_, lo, hi, n = paired_delta_ci(va, vb)
            drows.append({"comparison": f"{a}_minus_{b}", "metric": "sentence_support",
                          "task": task, "n_paired_papers": n,
                          "mean_a": float(np.mean(va)), "mean_b": float(np.mean(vb)),
                          "delta": d_, "ci_lo": lo, "ci_hi": hi})
            print(f"  support {a} - {b} {task:<8}n={n:<6}"
                  f"a={np.mean(va)*100:6.2f} b={np.mean(vb)*100:6.2f} "
                  f"d={d_*100:+6.2f} [{lo*100:+.2f}, {hi*100:+.2f}]", flush=True)
    with open(f"{D}/analysis/r10_support_differences.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(drows[0])); w.writeheader(); w.writerows(drows)
    print(f"[write] {len(drows)} rows -> r10_support_differences.csv", flush=True)

    gen = {}
    for c in CONDS:
        p = f"{D}/gen/{c}.jsonl"
        if not os.path.exists(p):
            continue
        g = {}
        for line in open(p):
            line = line.strip()
            if line:
                r = json.loads(line)
                g[r["id"]] = r
        gen[c] = g
    cases = []
    for c in ("iii_body", "iv_body_masked"):
        p = f"{D}/analysis/minicheck_outputs_{c}.csv"
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            if int(r["pred_label"]) == 0:
                cases.append({"type": "unsupported_output_sentence", "condition": c,
                              "id": r["id"], "task": r["task"],
                              "sent_idx": r["sent_idx"],
                              "support_prob": r["support_prob"],
                              "venue": r["venue"], "era": r["era"], "detail": ""})
    covp = f"{W}/R5_coverage/scores/minicheck_r10_iv.csv"
    if os.path.exists(covp):
        r5 = {}
        for line in open(f"{D}/gen_r5format/iv_body_masked.jsonl"):
            line = line.strip()
            if line:
                d = json.loads(line)
                r5[d["id"]] = d
        for r in csv.DictReader(open(covp)):
            if r["pairing"] == "coverage" and int(float(r["pred_label"])) == 0:
                d = r5.get(r["id"], {})
                au = [str(x) for x in d.get("author_contributions", [])]
                i = int(r["item_idx"])
                cases.append({"type": "missing_author_contribution",
                              "condition": "iv_body_masked", "id": r["id"],
                              "task": "contrib", "sent_idx": r["item_idx"],
                              "support_prob": r["support_prob"],
                              "venue": d.get("venue", ""), "era": d.get("era", ""),
                              "detail": au[i] if i < len(au) else ""})
    for p in glob.glob(f"{D}/analysis/r10_contradiction_cases*.csv"):
        for r in csv.DictReader(open(p)):
            cases.append({"type": "cross_level_contradiction",
                          "condition": r["file"], "id": r["id"], "task": r["pair"],
                          "sent_idx": "", "support_prob": "", "venue": "", "era": "",
                          "detail": (r["premise"][:200] + " || " + r["hypothesis"][:200])})
    random.Random(SEED_NEW).shuffle(cases)
    with open(f"{D}/analysis/r10_flagged_cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
    cnt = collections.Counter(c["type"] for c in cases)
    print(f"[write] {len(cases)} flagged cases -> r10_flagged_cases.csv "
          f"(seed {SEED_NEW} random order) {dict(cnt)}", flush=True)

if __name__ == "__main__":
    main()
