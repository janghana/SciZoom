import csv, glob, json, os, sys, time, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import mean_ci, unpaired_delta_ci

SZ = os.environ.get("SCIZOOM_ROOT", ".")
V1, V2 = f"{SZ}/NAACL2026/v1", f"{SZ}/NAACL2026/v2"
OUT = f"{SZ}/ACL_rebuttal_Oct/R1_provenance"
os.makedirs(OUT, exist_ok=True)

METRICS = ["rouge1", "rouge2", "rougeL", "bleu", "meteor", "bertscore"]
SOURCES = ["rule_validated", "llm_generated"]

def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")

def agg(rows, key_fields, task="contrib", metrics=METRICS, split=None, extra=None):
    out = []
    groups = collections.defaultdict(list)
    for r in rows:
        if split and r.get("split") != split:
            continue
        groups[tuple(r.get(k, "") for k in key_fields)].append(r)
    for gk in sorted(groups):
        g = groups[gk]
        for src in ["ALL"] + SOURCES:
            sel = g if src == "ALL" else [r for r in g if r.get("contrib_source") == src]
            if not sel:
                continue
            row = dict(zip(key_fields, gk))
            row["contrib_source"] = src
            row["task"] = task
            row["n"] = len(sel)
            for m in metrics:
                vals = [fnum(r.get(f"{task}_{m}")) for r in sel]
                vals = [v for v in vals if v == v]
                row[f"n_{m}"] = len(vals)
                if vals:
                    mu, lo, hi, _ = mean_ci(vals)
                    row[m] = mu; row[f"{m}_lo"] = lo; row[f"{m}_hi"] = hi
                else:
                    row[m] = row[f"{m}_lo"] = row[f"{m}_hi"] = ""
            if extra:
                row.update(extra)
            out.append(row)
    return out

def write_csv(path, rows):
    if not rows:
        print(f"[warn] nothing to write for {path}")
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[write] {len(rows)} rows -> {path}", flush=True)

def main():
    t0 = time.time()
    all_rows = []

    ps = read_rows(f"{V1}/01_split/per_sample_merged.csv")
    print(f"[load] per_sample_merged: {len(ps)} rows", flush=True)
    for r in ps:
        r["split"] = r.get("split", "")
    rows = agg(ps, ["model"], split="test", extra={"table": "T4_main_results",
                                                  "population": "test_split"})
    all_rows += rows
    all_rows += agg(ps, ["model"], extra={"table": "T4_main_results",
                                          "population": "full_corpus"})
    all_rows += agg(ps, ["model", "era"], split="test",
                    extra={"table": "TA13_era", "population": "test_split"})
    all_rows += agg([r for r in ps if r["venue"] in ("NeurIPS", "ICLR")],
                    ["model", "era"], split="test",
                    extra={"table": "TA13_era", "population": "test_NeurIPS_ICLR"})

    for task in ("abs", "tldr"):
        all_rows += agg(ps, ["model"], task=task, split="test",
                        extra={"table": "T4_main_results", "population": "test_split"})

    for p in sorted(glob.glob(f"{V1}/06_baselines/scores/*.csv")):
        name = os.path.basename(p)[:-4]
        rows = read_rows(p)
        all_rows += agg(rows, ["system", "condition"], split="test",
                        extra={"table": "TA3_baselines", "population": "test_split",
                               "file": name})

    for p in sorted(glob.glob(f"{SZ}/NAACL2026/v4/06_baselines_fixed/scores/*.csv")):
        name = os.path.basename(p)[:-4]
        all_rows += agg(read_rows(p), ["system", "condition"], split="test",
                        extra={"table": "TA3_baselines_v4fixed",
                               "population": "test_split", "file": name})

    for p in sorted(glob.glob(f"{V1}/09_cascaded/scores/*_cascaded.csv")):
        all_rows += agg(read_rows(p), ["system", "condition"], split="test",
                        extra={"table": "TA5_cascade", "population": "test_split"})

    for p in sorted(glob.glob(f"{V1}/12_masked_contribution/scores/*.csv")):
        all_rows += agg(read_rows(p), ["system", "condition"], split="test",
                        extra={"table": "TA6_masked", "population": "test_split"})

    for p in sorted(glob.glob(f"{V1}/08_truncation_ablation/scores/*.csv")
                    + glob.glob(f"{V2}/B3_head5k/scores/*.csv")
                    + glob.glob(f"{V2}/B2_llama_template/scores/*.csv")):
        tag = ("TA2_truncation" if "08_truncation" in p else
               "B3_head5k" if "B3_head5k" in p else "B2_llama_template")
        all_rows += agg(read_rows(p), ["system", "condition"], split="test",
                        extra={"table": tag, "population": "test_split",
                               "file": os.path.basename(p)[:-4]})

    for p in sorted(glob.glob(f"{V1}/10_finetune/scores/*.csv")):
        all_rows += agg(read_rows(p), ["system", "condition"], split="test",
                        extra={"table": "TA4_led", "population": "test_split",
                               "file": os.path.basename(p)[:-4]})

    WK = f"{SZ}/ACL_rebuttal_Oct"
    for p in sorted(glob.glob(f"{WK}/R4_led/*/scores/*.csv")):
        all_rows += agg(read_rows(p), ["system", "condition"], split="test",
                        extra={"table": "R4_led_new", "population": "test_split",
                               "file": os.path.basename(p)[:-4]})

    for p in sorted(glob.glob(f"{WK}/R3_fair_comparison/*/scores/*.csv")):
        all_rows += agg(read_rows(p), ["system", "condition"], split="test",
                        extra={"table": "R3_new", "population": "test_split",
                               "file": os.path.basename(p)[:-4]})

    for p in sorted(glob.glob(f"{WK}/R10_strong_model/scores/*.csv")):
        all_rows += agg(read_rows(p), ["system", "condition"], split="test",
                        extra={"table": "R10_strong_model", "population": "test_split",
                               "file": os.path.basename(p)[:-4]})

    write_csv(f"{OUT}/r1_scores_by_source.csv", all_rows)

    corpus_src, corpus_meta = {}, {}
    with open(f"{SZ}/SciZoom/scizoom_text_clean.jsonl") as f:
        for line in f:
            d = json.loads(line)
            corpus_src[d["id"]] = d.get("contrib_source")
            corpus_meta[d["id"]] = (d["venue"], d["year"])
    fix = {}
    with open(f"{SZ}/SciZoom/pre_analysis/iclr_2023_contributions.jsonl") as f:
        for line in f:
            d = json.loads(line)
            fix[d["id"]] = d["contrib_source"]
    n_fix = 0
    for k, v in fix.items():
        if corpus_src.get(k) is None:
            corpus_src[k] = v; n_fix += 1
    print(f"[emb] contrib_source repaired for {n_fix} ids", flush=True)

    emb_rows = []
    for p in sorted(glob.glob(f"{SZ}/SciZoom/scripts_llm/embedding_similarity/"
                              f"*_embedding_sim.csv")):
        if os.path.basename(p).startswith("aggregate"):
            continue
        model = os.path.basename(p).replace("_embedding_sim.csv", "")
        rs = read_rows(p)
        for r in rs:
            r["model"] = model
            r["contrib_source"] = corpus_src.get(r["id"], "")
            r["contrib_sim_contrib"] = r.get("sim_contrib")
            r["contrib_sim_abstract"] = r.get("sim_abstract")
            r["contrib_sim_tldr"] = r.get("sim_tldr")
        emb_rows += agg(rs, ["model", "era"], task="contrib",
                        metrics=["sim_contrib", "sim_abstract", "sim_tldr"],
                        extra={"table": "T10_embedding_sim", "population": "full_corpus"})
    write_csv(f"{OUT}/r1_embedding_sim_by_source.csv", emb_rows)

    fact_rows = []
    for p in sorted(glob.glob(f"{V1}/13_output_factuality/minicheck_outputs_*.csv")):
        model = os.path.basename(p).replace("minicheck_outputs_", "")[:-4]
        rs = read_rows(p)
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rs:
            src = corpus_src.get(r["id"], "")
            for s in ("ALL", src):
                by[(r["task"], s)][r["id"]].append(int(r["pred_label"]))
        for (task, src), papers in sorted(by.items()):
            if src == "":
                continue
            sent = [v for vs in papers.values() for v in vs]
            full = [1 if all(vs) else 0 for vs in papers.values()]
            from common.stats import clopper_pearson
            m1, l1, h1 = clopper_pearson(sum(sent), len(sent))
            m2, l2, h2 = clopper_pearson(sum(full), len(full))
            fact_rows.append({"table": "TA7_factuality", "model": model, "task": task,
                              "contrib_source": src, "n_sent": len(sent),
                              "sent_support": m1, "sent_lo": l1, "sent_hi": h1,
                              "n_papers": len(papers), "paper_all_supported": m2,
                              "paper_lo": l2, "paper_hi": h2})
    write_csv(f"{OUT}/r1_output_factuality_by_source.csv", fact_rows)
    print(f"[done] {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
