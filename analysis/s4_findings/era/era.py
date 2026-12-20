import collections, csv, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import unpaired_delta_ci, mean_ci

SZ = os.environ.get("SCIZOOM_ROOT", ".")
W = f"{SZ}/ACL_rebuttal_Oct"
OUT = f"{W}/R3_fair_comparison"
MODELS = ["Mistral-7B-Instruct-v0.1", "Mistral-7B-Instruct-v0.3",
          "Meta-Llama-3-8B-Instruct", "Llama-3.1-8B-Instruct",
          "Qwen-7B-Chat", "Qwen2-7B-Instruct"]
TASKS = ["abs", "contrib", "tldr"]
METRICS = ["rouge1", "rouge2", "rougeL", "bleu", "meteor", "bertscore"]
REF = {"abs": "abstract", "contrib": "contributions", "tldr": "tldr"}
ERA_VENUES = ["NeurIPS", "ICLR"]
SRCS = ["ALL", "rule_validated", "llm_generated"]
CONDS = [("published", None),
         ("T0", f"{SZ}/NAACL2026/v1/08_truncation_ablation/scores/*_T0.csv"),
         ("R3b", f"{OUT}/b_chat_template/scores/*_R3b.csv"),
         ("R3c", f"{OUT}/c_json_schema/scores/*_R3c.csv")]

def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")

def main():
    from common.corpus import load_corpus, load_split
    corpus = {p["id"]: p for p in load_corpus(with_text=False)}
    split = load_split()
    dec = {}
    with open(f"{SZ}/NAACL2026/v2/A1_decisions/decisions.csv") as f:
        for r in csv.DictReader(f):
            dec[r["id"]] = r["decision"]

    pop = {}
    for pid, p in corpus.items():
        if split.get(pid) != "test" or p["venue"] not in ERA_VENUES:
            continue
        d = dec.get(pid, "accepted" if p["era"] == "post" else "unknown")
        if d != "accepted":
            continue
        pop[pid] = p
    n_pre = sum(1 for p in pop.values() if p["era"] == "pre")
    print(f"[pop] test ∩ (NeurIPS, ICLR) ∩ accepted: {len(pop)} papers "
          f"({n_pre} earlier, {len(pop)-n_pre} later)", flush=True)
    has_ref = {tk: {i for i in pop if pop[i].get(REF[tk])} for tk in TASKS}
    print("[pop] with a reference: "
          + ", ".join(f"{k}={len(v)}" for k, v in has_ref.items()), flush=True)

    data = collections.defaultdict(dict)
    ps = collections.defaultdict(dict)
    with open(f"{SZ}/NAACL2026/v1/01_split/per_sample_merged.csv") as f:
        for r in csv.DictReader(f):
            if r.get("split") == "test" and r["id"] in pop:
                ps[r["model"]][r["id"]] = r
    for m in MODELS:
        data["published"][m] = ps[m]
    for name, pat in CONDS[1:]:
        for path in sorted(glob.glob(pat)):
            base = os.path.basename(path)[:-4]
            if base.startswith("SMOKE"):
                continue
            sysname = base.rsplit("_", 1)[0]
            d = {}
            with open(path) as f:
                for r in csv.DictReader(f):
                    if r["id"] in pop:
                        d[r["id"]] = r
            data[name][sysname] = d
    for name, _ in CONDS:
        print(f"[load] {name:<10}" + ", ".join(
            f"{m.split('-')[0]}={len(data[name].get(m, {}))}" for m in MODELS),
            flush=True)

    rows = []
    for name, _ in CONDS:
        for m in MODELS:
            d = data[name].get(m)
            if not d:
                continue
            for tk in TASKS:
                for src in SRCS:
                    if tk != "contrib" and src != "ALL":
                        continue
                    sel = {i for i in has_ref[tk]
                           if src == "ALL" or pop[i].get("contrib_source") == src}
                    if not sel:
                        continue
                    for basis in ("own_valid", "unconditional"):
                        row = {"condition": name, "system": m, "task": tk,
                               "contrib_source": src, "basis": basis}
                        for era in ("pre", "post"):
                            row[f"n_pop_{era}"] = sum(
                                1 for i in sel if pop[i]["era"] == era)
                        ok = True
                        vals = {}
                        for era in ("pre", "post"):
                            v = []
                            for i in sorted(sel):
                                if pop[i]["era"] != era:
                                    continue
                                x = fnum(d.get(i, {}).get(f"{tk}_rougeL"))
                                if basis == "own_valid":
                                    if x == x:
                                        v.append(i)
                                else:
                                    v.append(i)
                            vals[era] = v
                            row[f"n_{era}"] = len(v)
                            if len(v) < 30:
                                ok = False
                        if not ok:
                            continue
                        for met in METRICS:
                            a, b = [], []
                            for era, acc in (("post", a), ("pre", b)):
                                for i in vals[era]:
                                    x = fnum(d.get(i, {}).get(f"{tk}_{met}"))
                                    if basis == "unconditional":
                                        acc.append(0.0 if x != x else x)
                                    elif x == x:
                                        acc.append(x)
                            if len(a) < 30 or len(b) < 30:
                                continue
                            dl, lo, hi, na, nb = unpaired_delta_ci(a, b)
                            row[f"{met}_pre"] = float(np.mean(b))
                            row[f"{met}_post"] = float(np.mean(a))
                            row[f"{met}_delta"] = dl
                            row[f"{met}_lo"] = lo
                            row[f"{met}_hi"] = hi
                        rows.append(row)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(f"{OUT}/r3c_era_by_condition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r3c_era_by_condition.csv", flush=True)

    SHORT = {"Mistral-7B-Instruct-v0.1": "Mistral-v0.1",
             "Mistral-7B-Instruct-v0.3": "Mistral-v0.3",
             "Meta-Llama-3-8B-Instruct": "Llama-3-8B",
             "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
             "Qwen-7B-Chat": "Qwen-7B-Chat", "Qwen2-7B-Instruct": "Qwen2-7B"}
    for tk in TASKS:
        for src in (["ALL", "rule_validated", "llm_generated"] if tk == "contrib"
                    else ["ALL"]):
            print(f"\n### {tk} / {src} / own_valid, ROUGE-L x100, later minus earlier",
                  flush=True)
            print(f"{'system':<16}" + "".join(f"{c:>26}" for c, _ in CONDS), flush=True)
            for m in MODELS:
                cells = []
                for c, _ in CONDS:
                    r = [x for x in rows if x["condition"] == c and x["system"] == m
                         and x["task"] == tk and x["contrib_source"] == src
                         and x["basis"] == "own_valid"]
                    if r and r[0].get("rougeL_delta") is not None:
                        r = r[0]
                        cells.append(f"{r['rougeL_delta']*100:+6.2f} "
                                     f"[{r['rougeL_lo']*100:+.2f},{r['rougeL_hi']*100:+.2f}]")
                    else:
                        cells.append("--")
                print(f"{SHORT[m]:<16}" + "".join(f"{x:>26}" for x in cells), flush=True)

if __name__ == "__main__":
    main()
