import collections, csv, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import mean_ci, paired_delta_ci

SZ = os.environ.get("SCIZOOM_ROOT", ".") + "/"
V1, V2 = f"{SZ}/NAACL2026/v1", f"{SZ}/NAACL2026/v2"
WK = f"{SZ}/ACL_rebuttal_Oct"
OUT3, OUT4 = f"{WK}/R3_fair_comparison", f"{WK}/R4_led"

MODELS = ["Mistral-7B-Instruct-v0.1", "Mistral-7B-Instruct-v0.3",
          "Meta-Llama-3-8B-Instruct", "Llama-3.1-8B-Instruct",
          "Qwen-7B-Chat", "Qwen2-7B-Instruct"]
TASKS = ["abs", "contrib", "tldr"]
METRICS = ["rouge1", "rouge2", "rougeL", "bleu", "meteor", "bertscore"]
REF = {"abs": "abstract", "contrib": "contributions", "tldr": "tldr"}
SOURCES = ["ALL", "rule_validated", "llm_generated"]

def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")

def read_scores(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get("split") not in (None, "", "test"):
                continue
            out[r["id"]] = r
    return out

def collect():
    data = collections.defaultdict(dict)
    ps = collections.defaultdict(dict)
    with open(f"{V1}/01_split/per_sample_merged.csv") as f:
        for r in csv.DictReader(f):
            if r.get("split") == "test":
                ps[r["model"]][r["id"]] = r
    for m in MODELS:
        data["published"][m] = ps[m]
    for pat, cond, strip in (
            (f"{V1}/08_truncation_ablation/scores/*_T0.csv", "T0_fixed", "_T0"),
            (f"{OUT3}/b_chat_template/scores/*_R3b.csv", "R3b_chat", "_R3b"),
            (f"{OUT3}/c_json_schema/scores/*_R3c.csv", "R3c_json", "_R3c"),
            (f"{OUT3}/d_led_input/scores/*_R4c.csv", "R4c_led_input", "_R4c"),
            (f"{OUT3}/e_led_input_json/scores/*_R4cJ.csv", "R4cJ_led_input_json",
             "_R4cJ")):
        for p in sorted(glob.glob(pat)):
            name = os.path.basename(p)[:-4]
            if name.startswith("SMOKE"):
                continue
            data[cond][name.replace(strip, "")] = read_scores(p)

    for p in sorted(glob.glob(f"{WK}/R10_strong_model/scores/*.csv")):
        cond = os.path.basename(p)[:-4]
        if cond.startswith("SMOKE"):
            continue
        data[f"R10_{cond}"]["Qwen3.5-27B"] = read_scores(p)

    led = collections.defaultdict(dict)
    for p in sorted(glob.glob(f"{V1}/10_finetune/scores/*_mixed__test_*.csv")):
        task = os.path.basename(p).split("_mixed__")[0]
        for pid, r in read_scores(p).items():
            led.setdefault(("LED_16384", "LED"), {}).setdefault(pid, {}).update(
                {k: v for k, v in r.items() if k.startswith(task + "_")})
    for p in sorted(glob.glob(f"{OUT4}/a_chars10k_infer/scores/*.csv")):
        for pid, r in read_scores(p).items():
            led.setdefault(("LED_chars10k_inf", "LED"), {})[pid] = r
    for p in sorted(glob.glob(f"{OUT4}/b_trained_on_chars10k/scores/*__test_*.csv")):
        task = os.path.basename(p).split("_mixed__")[0]
        for pid, r in read_scores(p).items():
            led.setdefault(("LED_chars10k_tr", "LED"), {}).setdefault(pid, {}).update(
                {k: v for k, v in r.items() if k.startswith(task + "_")})
    for (cond, sysname), d in led.items():
        data[cond][sysname] = d
    for cond in sorted(data):
        for s in sorted(data[cond]):
            print(f"[load] {cond:<18}{s:<28}{len(data[cond][s])} papers", flush=True)
    return data

def main():
    t0 = time.time()
    from common.corpus import load_corpus, load_split
    corpus = {p["id"]: p for p in load_corpus(with_text=False)}
    split = load_split()
    test = sorted(i for i in corpus if split.get(i) == "test")
    has_ref = {tk: set(i for i in test if corpus[i].get(REF[tk])) for tk in TASKS}
    src = {i: corpus[i].get("contrib_source") for i in test}
    data = collect()

    rows = []
    for cond in sorted(data):
        for sysname, d in sorted(data[cond].items()):
            for tk in TASKS:
                pop = has_ref[tk]
                valid = set(i for i in d
                            if i in pop and str(d[i].get(f"{tk}_rougeL", "")) != ""
                            and fnum(d[i].get(f"{tk}_rougeL")) == fnum(d[i].get(f"{tk}_rougeL")))
                for source in SOURCES:
                    sel = valid if source == "ALL" else {i for i in valid
                                                         if src.get(i) == source}
                    psel = pop if source == "ALL" else {i for i in pop
                                                        if src.get(i) == source}
                    if tk != "contrib" and source != "ALL":
                        continue
                    if not psel:
                        continue
                    row0 = {"condition": cond, "system": sysname, "task": tk,
                            "contrib_source": source, "n_population": len(psel),
                            "n_valid": len(sel),
                            "format_pass_pct": len(sel) / len(psel) * 100}
                    for basis in ("own_valid", "unconditional"):
                        row = dict(row0, basis=basis)
                        for met in METRICS:
                            if basis == "own_valid":
                                v = [fnum(d[i].get(f"{tk}_{met}")) for i in sorted(sel)]
                                v = [x for x in v if x == x]
                            else:
                                v = []
                                for i in sorted(psel):
                                    x = fnum(d.get(i, {}).get(f"{tk}_{met}"))
                                    v.append(0.0 if x != x else x)
                            if not v:
                                continue
                            m, lo, hi, n = mean_ci(v)
                            row[met] = m; row[f"{met}_lo"] = lo; row[f"{met}_hi"] = hi
                            row[f"n_{met}"] = n
                        rows.append(row)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(f"{OUT3}/r3r4_conditions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT3}/r3r4_conditions.csv", flush=True)

    diffs = []

    def pair(cond_a, sys_a, cond_b, sys_b, label, metrics=("rougeL", "bertscore")):
        da = data.get(cond_a, {}).get(sys_a)
        db = data.get(cond_b, {}).get(sys_b)
        if not da or not db:
            return
        for tk in TASKS:
            for source in SOURCES:
                if tk != "contrib" and source != "ALL":
                    continue
                pop = has_ref[tk]
                common = [i for i in sorted(pop)
                          if i in da and i in db
                          and (source == "ALL" or src.get(i) == source)]
                for met in metrics:
                    a = [fnum(da[i].get(f"{tk}_{met}")) for i in common]
                    b = [fnum(db[i].get(f"{tk}_{met}")) for i in common]
                    keep = [j for j in range(len(a)) if a[j] == a[j] and b[j] == b[j]]
                    if len(keep) < 50:
                        continue
                    d_, lo, hi, n = paired_delta_ci([a[j] for j in keep],
                                                    [b[j] for j in keep])
                    diffs.append({"comparison": label, "a": f"{cond_a}/{sys_a}",
                                  "b": f"{cond_b}/{sys_b}", "task": tk,
                                  "contrib_source": source, "metric": met,
                                  "n_paired": n,
                                  "mean_a": float(np.mean([a[j] for j in keep])),
                                  "mean_b": float(np.mean([b[j] for j in keep])),
                                  "delta": d_, "ci_lo": lo, "ci_hi": hi})

    ALLMET = tuple(METRICS)
    for m in MODELS:
        pair("T0_fixed", m, "published", m,
             "D1_retry_scheme_published_minus_T0", ALLMET)
        pair("R3b_chat", m, "T0_fixed", m, "D2_template_T0_minus_R3b", ALLMET)
        pair("R3c_json", m, "R3b_chat", m, "D3_json_forcing_R3b_minus_R3c", ALLMET)
        pair("R3b_chat", m, "published", m, "R3b_chat_template_minus_published")
        pair("R4c_led_input", m, "R3b_chat", m, "R4c_zero_shot_input_length_effect")
        pair("R4cJ_led_input_json", m, "R3c_json", m,
             "R4cJ_zero_shot_input_length_effect_json_forced")
    pair("LED_chars10k_tr", "LED", "LED_chars10k_inf", "LED",
         "R4b_training_input_matched_minus_inference_only")
    pair("LED_16384", "LED", "LED_chars10k_tr", "LED",
         "R4_LED_input_length_effect")
    pair("LED_16384", "LED", "LED_chars10k_inf", "LED",
         "R4_LED_16384_minus_inference_on_short_input")
    for m in MODELS:
        pair("LED_chars10k_tr", "LED", "R3b_chat", m,
             "R4_finetuning_effect_at_the_same_input")

    ALLMET2 = tuple(METRICS)
    pair("R10_iii_body", "Qwen3.5-27B", "R10_ii_abstract_only", "Qwen3.5-27B",
         "R10_body_minus_abstract_only", ALLMET2)
    pair("R10_i_published_input", "Qwen3.5-27B", "R10_ii_abstract_only",
         "Qwen3.5-27B", "R10_published_input_minus_abstract_only", ALLMET2)
    pair("R10_iii_body", "Qwen3.5-27B", "R10_i_published_input", "Qwen3.5-27B",
         "R10_body_minus_published_input", ALLMET2)
    if diffs:
        with open(f"{OUT4}/r4_paired_differences.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(diffs[0])); w.writeheader()
            w.writerows(diffs)
        print(f"[write] {len(diffs)} rows -> {OUT4}/r4_paired_differences.csv",
              flush=True)
        for r in diffs:
            if r["metric"] == "rougeL" and r["task"] == "contrib" \
                    and r["contrib_source"] == "ALL":
                print(f"  {r['comparison'][:46]:<48}{r['a'][:34]:<36}"
                      f"n={r['n_paired']:<6}d={r['delta']*100:+7.2f} "
                      f"[{r['ci_lo']*100:+.2f}, {r['ci_hi']*100:+.2f}]", flush=True)

    from scipy.stats import kendalltau
    ranks = []
    by = collections.defaultdict(dict)
    for r in rows:
        if r["system"] in MODELS and r["contrib_source"] == "ALL":
            by[(r["task"], "rougeL", r["basis"])].setdefault(
                r["condition"], {})[r["system"]] = r.get("rougeL")
    for (tk, met, basis), cd in sorted(by.items()):
        conds = sorted(cd)
        for i in range(len(conds)):
            for j in range(i + 1, len(conds)):
                a, b = cd[conds[i]], cd[conds[j]]
                ms = [m for m in MODELS if a.get(m) is not None
                      and b.get(m) is not None]
                if len(ms) < 3:
                    continue
                t, p = kendalltau([a[m] for m in ms], [b[m] for m in ms])
                ranks.append({"task": tk, "metric": met, "basis": basis,
                              "cond_a": conds[i], "cond_b": conds[j],
                              "n_systems": len(ms), "kendall_tau": t, "p": p})
        for c in conds:
            ms = [m for m in MODELS if cd[c].get(m) is not None]
            if ms:
                ranks.append({"task": tk, "metric": met, "basis": basis,
                              "cond_a": c, "cond_b": "ORDER",
                              "n_systems": len(ms),
                              "kendall_tau": "|".join(
                                  sorted(ms, key=lambda m: -cd[c][m])), "p": ""})
    with open(f"{OUT3}/r3_rank_agreement.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ranks[0])); w.writeheader(); w.writerows(ranks)
    print(f"[write] {len(ranks)} rows -> {OUT3}/r3_rank_agreement.csv", flush=True)
    print(f"[done] {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
