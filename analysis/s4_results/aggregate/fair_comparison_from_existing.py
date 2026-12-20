import collections, csv, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import mean_ci, paired_delta_ci, clopper_pearson

SZ = os.environ.get("SCIZOOM_ROOT", ".")
V1, V2 = f"{SZ}/NAACL2026/v1", f"{SZ}/NAACL2026/v2"
GEN = f"{SZ}/SciZoom/scripts_llm"
OUT = f"{SZ}/ACL_rebuttal_Oct/R3_fair_comparison"
os.makedirs(OUT, exist_ok=True)

MODELS = ["Mistral-7B-Instruct-v0.1", "Mistral-7B-Instruct-v0.3",
          "Meta-Llama-3-8B-Instruct", "Llama-3.1-8B-Instruct",
          "Qwen-7B-Chat", "Qwen2-7B-Instruct"]
TASKS = ["abs", "contrib", "tldr"]
METRICS = ["rouge1", "rouge2", "rougeL", "bleu", "meteor", "bertscore"]
REF = {"abs": "abstract", "contrib": "contributions", "tldr": "tldr"}

def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")

def attempts_from_raw():
    rows = []
    for d in ("benchmark_results_smart_v4", "benchmark_results_smart_v3"):
        per = collections.defaultdict(lambda: collections.Counter())
        ids = collections.defaultdict(set)
        for p in sorted(glob.glob(f"{GEN}/{d}/*_part_*.jsonl")):
            m = os.path.basename(p).split("_part_")[0]
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if r["id"] in ids[m]:
                        continue
                    ids[m].add(r["id"])
                    per[m][(r.get("status"), r.get("attempts"))] += 1
        for m in sorted(per):
            tot = sum(per[m].values())
            if not tot:
                continue
            cum = 0
            row = {"source": d, "model": m, "n_records": tot}
            for a in (1, 2, 3):
                cum += per[m][("success", a)]
                row[f"pass_attempt_{a}"] = per[m][("success", a)] / tot * 100
                row[f"pass_cum_{a}"] = cum / tot * 100
            row["failed_after_3"] = per[m][("failed", 3)] / tot * 100
            rows.append(row)
            print(f"  [{d}] {m:<28}n={tot:<7}1st={row['pass_attempt_1']:6.2f}%  "
                  f"cum2={row['pass_cum_2']:6.2f}%  cum3={row['pass_cum_3']:6.2f}%",
                  flush=True)
    return rows

def attempts_from_gen(pattern, tag):
    rows = []
    for p in sorted(glob.glob(pattern)):
        base = os.path.basename(p)
        if base.startswith("SMOKE"):
            continue
        per = collections.Counter(); seen = set()
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r["id"] in seen:
                    continue
                seen.add(r["id"])
                per[(r.get("status"), r.get("attempts"))] += 1
        tot = sum(per.values())
        if not tot:
            continue
        cum = 0
        row = {"source": tag, "model": base.replace(".jsonl", ""), "n_records": tot}
        for a in (1, 2, 3):
            cum += per[("success", a)]
            row[f"pass_attempt_{a}"] = per[("success", a)] / tot * 100
            row[f"pass_cum_{a}"] = cum / tot * 100
        row["failed_after_3"] = per[("failed", 3)] / tot * 100
        rows.append(row)
        print(f"  [{tag}] {row['model']:<34}n={tot:<6}1st={row['pass_attempt_1']:6.2f}% "
              f"cum3={row['pass_cum_3']:6.2f}%", flush=True)
    return rows

def main():
    t0 = time.time()
    print("=== 1. format pass rate by attempt, published run ===", flush=True)
    rows = attempts_from_raw()
    print("=== 1b. format pass rate by attempt, T0 re-run (fixed input) ===", flush=True)
    rows += attempts_from_gen(f"{V1}/08_truncation_ablation/gen/*_T0.jsonl", "T0_fixed_input")
    rows += attempts_from_gen(f"{V2}/B2_llama_template/gen/*_T0_fixed.jsonl",
                              "T0_template_repaired")
    rows += attempts_from_gen(f"{SZ}/ACL_rebuttal_Oct/R3_fair_comparison/"
                              f"b_chat_template/gen/*_R3b.jsonl", "R3b_chat_template")
    rows += attempts_from_gen(f"{SZ}/ACL_rebuttal_Oct/R3_fair_comparison/"
                              f"c_json_schema/gen/*_R3c.jsonl", "R3c_json_schema")
    rows += attempts_from_gen(f"{SZ}/ACL_rebuttal_Oct/R3_fair_comparison/"
                              f"d_led_input/gen/*_R4c.jsonl", "R4c_led_input")
    rows += attempts_from_gen(f"{SZ}/ACL_rebuttal_Oct/R3_fair_comparison/"
                              f"e_led_input_json/gen/*_R4cJ.jsonl",
                              "R4cJ_led_input_json")
    rows += attempts_from_gen(f"{SZ}/ACL_rebuttal_Oct/R10_strong_model/gen/*.jsonl",
                              "R10_strong_model")
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(f"{OUT}/r3a_format_pass_by_attempt.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"[write] -> {OUT}/r3a_format_pass_by_attempt.csv", flush=True)

    sys.path.insert(0, f"{SZ}/NAACL2026/v1/code")
    from common.corpus import load_corpus, load_split
    corpus = {p["id"]: p for p in load_corpus(with_text=False)}
    split = load_split()
    test_ids = [i for i in corpus if split.get(i) == "test"]
    has_ref = {tk: set(i for i in test_ids if corpus[i].get(REF[tk]))
               for tk in TASKS}
    print(f"[pop] test papers: {len(test_ids)}; with reference: "
          + ", ".join(f"{k}={len(v)}" for k, v in has_ref.items()), flush=True)

    ps = collections.defaultdict(dict)
    with open(f"{V1}/01_split/per_sample_merged.csv") as f:
        for r in csv.DictReader(f):
            if r.get("split") == "test":
                ps[r["model"]][r["id"]] = r
    for m in MODELS:
        print(f"[load] {m}: {len(ps[m])} scored test papers", flush=True)

    first_ok = collections.defaultdict(set)
    any_ok = collections.defaultdict(set)
    for d in ("benchmark_results_smart_v4", "benchmark_results_smart_v3"):
        for p in sorted(glob.glob(f"{GEN}/{d}/*_part_*.jsonl")):
            m = os.path.basename(p).split("_part_")[0]
            if m not in MODELS:
                continue
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if r.get("status") == "success":
                        any_ok[m].add(r["id"])
                        if r.get("attempts") == 1:
                            first_ok[m].add(r["id"])

    rows2 = []
    for m in MODELS:
        fo = first_ok[m] & set(ps[m])
        ao = any_ok[m] & set(ps[m])
        for tk in TASKS:
            for met in METRICS:
                for tag, sel in (("attempt1_only", fo), ("retry_inclusive", ao),
                                 ("all_scored", set(ps[m]))):
                    vals = [fnum(ps[m][i].get(f"{tk}_{met}")) for i in sorted(sel)]
                    vals = [v for v in vals if v == v]
                    if not vals:
                        continue
                    mu, lo, hi, n = mean_ci(vals)
                    rows2.append({"model": m, "task": tk, "metric": met,
                                  "subset": tag, "n": n, "mean": mu,
                                  "ci_lo": lo, "ci_hi": hi})
        print(f"[attempt1] {m:<28}first_ok&scored={len(fo):<7}"
              f"any_ok&scored={len(ao):<7}scored={len(ps[m])}", flush=True)
    with open(f"{OUT}/r3a_scores_attempt1_vs_retry.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows2[0])); w.writeheader(); w.writerows(rows2)
    print(f"[write] -> {OUT}/r3a_scores_attempt1_vs_retry.csv", flush=True)

    rows3 = []
    rank_tables = {}
    for tk in TASKS:
        pop = has_ref[tk]
        valid = {m: set(i for i in ps[m] if i in pop
                        and fnum(ps[m][i].get(f"{tk}_rougeL")) == fnum(ps[m][i].get(f"{tk}_rougeL"))
                        and ps[m][i].get(f"{tk}_rougeL") != "")
                 for m in MODELS}
        common = set.intersection(*[valid[m] for m in MODELS])
        print(f"[common] task={tk}: population={len(pop)} common={len(common)}",
              flush=True)
        for met in METRICS:
            pub, com, unc = {}, {}, {}
            for m in MODELS:
                v = [fnum(ps[m][i].get(f"{tk}_{met}")) for i in sorted(valid[m])]
                v = [x for x in v if x == x]
                if v:
                    mu, lo, hi, n = mean_ci(v)
                    pub[m] = mu
                    rows3.append({"basis": "published_population", "task": tk,
                                  "metric": met, "model": m, "n": n, "mean": mu,
                                  "ci_lo": lo, "ci_hi": hi})
                vc = [fnum(ps[m][i].get(f"{tk}_{met}")) for i in sorted(common)]
                vc = [x for x in vc if x == x]
                if vc:
                    mu, lo, hi, n = mean_ci(vc)
                    com[m] = mu
                    rows3.append({"basis": "common_examples", "task": tk,
                                  "metric": met, "model": m, "n": n, "mean": mu,
                                  "ci_lo": lo, "ci_hi": hi})
                vu = []
                for i in sorted(pop):
                    x = fnum(ps[m].get(i, {}).get(f"{tk}_{met}"))
                    vu.append(0.0 if x != x else x)
                mu, lo, hi, n = mean_ci(vu)
                unc[m] = mu
                rows3.append({"basis": "unconditional", "task": tk, "metric": met,
                              "model": m, "n": n, "mean": mu, "ci_lo": lo, "ci_hi": hi})
            rank_tables[(tk, met)] = (pub, com, unc)
    with open(f"{OUT}/r3a_three_bases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows3[0])); w.writeheader(); w.writerows(rows3)
    print(f"[write] -> {OUT}/r3a_three_bases.csv", flush=True)

    from scipy.stats import kendalltau
    rows5 = []
    for (tk, met), (pub, com, unc) in sorted(rank_tables.items()):
        ms = [m for m in MODELS if m in pub and m in com and m in unc]
        if len(ms) < 3:
            continue
        v = {"published": [pub[m] for m in ms], "common": [com[m] for m in ms],
             "unconditional": [unc[m] for m in ms]}
        for a, b in (("published", "common"), ("published", "unconditional"),
                     ("common", "unconditional")):
            t, p = kendalltau(v[a], v[b])
            rows5.append({"task": tk, "metric": met, "pair": f"{a}_vs_{b}",
                          "n_systems": len(ms), "kendall_tau": t, "p": p})
        rows5.append({"task": tk, "metric": met, "pair": "order_published",
                      "n_systems": len(ms),
                      "kendall_tau": "|".join(sorted(ms, key=lambda m: -pub[m])),
                      "p": ""})
        rows5.append({"task": tk, "metric": met, "pair": "order_common",
                      "n_systems": len(ms),
                      "kendall_tau": "|".join(sorted(ms, key=lambda m: -com[m])),
                      "p": ""})
        rows5.append({"task": tk, "metric": met, "pair": "order_unconditional",
                      "n_systems": len(ms),
                      "kendall_tau": "|".join(sorted(ms, key=lambda m: -unc[m])),
                      "p": ""})
    with open(f"{OUT}/r3a_kendall_tau.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows5[0])); w.writeheader(); w.writerows(rows5)
    print(f"[write] -> {OUT}/r3a_kendall_tau.csv", flush=True)
    for r in rows5:
        if r["pair"].startswith("order") and r["metric"] == "rougeL":
            print(f"  {r['task']:<8}{r['pair']:<22}{r['kendall_tau']}", flush=True)
        elif r["metric"] == "rougeL" and not r["pair"].startswith("order"):
            print(f"  {r['task']:<8}{r['pair']:<28}tau={r['kendall_tau']:+.3f}", flush=True)
    print(f"[done] {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
