import collections, csv, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import (rate_ratio_ci, mannwhitney_rank_biserial, unpaired_delta_ci,
                 clopper_pearson, SEED_NEW)
from linguistic import (FORMULAIC_PHRASES, HEDGING_WORDS, ASSERTIVE_WORDS,
                           count_phrases, count_words, word_count)

SZ = os.environ.get("SCIZOOM_ROOT", ".")
V1, V2 = f"{SZ}/NAACL2026/v1", f"{SZ}/NAACL2026/v2"
OUT = f"{SZ}/ACL_rebuttal_Oct/R7_ml_specific"
os.makedirs(OUT, exist_ok=True)
ERA_VENUES = ["NeurIPS", "ICLR"]

LLM_TOPIC_KEYWORDS = ["language model", "LLM", "GPT", "ChatGPT",
                      "instruction tuning", "in-context learning", "RLHF"]
CLAIM_MARKERS = {
    "sota": ["state-of-the-art", "state of the art", "SOTA"],
    "superiority": ["outperform*", "surpass*", "superior"],
    "novelty": ["novel", "for the first time"],
    "quantified": r'\d+(\.\d+)?\s?(%|x\b|×)',
}

MODEL_ORDER = ["Qwen-7B-Chat", "Mistral-7B-Instruct-v0.1",
               "Meta-Llama-3-8B-Instruct", "Mistral-7B-Instruct-v0.3",
               "Qwen2-7B-Instruct", "Llama-3.1-8B-Instruct"]

def _kw_patterns(words):
    pats = []
    for w in words:
        if " " in w or "-" in w:
            pats.append(re.compile(re.escape(w.lower()).replace(r"\ ", r"[\s\-]"),
                                   re.IGNORECASE))
        else:
            pats.append(re.compile(r"\b" + re.escape(w.lower()) + r"s?\b",
                                   re.IGNORECASE))
    return pats

LLM_PATS = _kw_patterns(LLM_TOPIC_KEYWORDS)

def is_llm_topic(title, keywords):
    hay = (title or "") + " " + " ".join(keywords or [])
    return any(p.search(hay) for p in LLM_PATS)

def claim_count(text, family):
    spec = CLAIM_MARKERS[family]
    t = text.lower()
    if family == "quantified":
        return len(re.findall(spec, text))
    n = 0
    for m in spec:
        if m.endswith("*"):
            n += len(re.findall(r"\b" + re.escape(m[:-1].lower()) + r"\w*", t))
        else:
            n += t.count(m.lower())
    return n

def build():
    from common.corpus import load_corpus, load_split
    corpus = load_corpus(with_text=True)
    split = load_split()
    dec = {}
    with open(f"{V2}/A1_decisions/decisions.csv") as f:
        for r in csv.DictReader(f):
            dec[r["id"]] = r["decision"]
    recs = []
    for p in corpus:
        ab = p.get("abstract") or ""
        if not ab or len(ab) < 50:
            continue
        wc = word_count(ab)
        if wc < 10:
            continue
        ft = p.get("full_text") or ""
        r = {"id": p["id"], "venue": p["venue"], "year": p["year"], "era": p["era"],
             "split": split.get(p["id"], ""),
             "decision": dec.get(p["id"], "accepted" if p["era"] == "post" else "unknown"),
             "abstract_words": wc, "fulltext_words": len(ft.split()),
             "formulaic_freq": count_phrases(ab, FORMULAIC_PHRASES) / wc * 1000,
             "hedging_freq": count_words(ab, HEDGING_WORDS) / wc * 1000,
             "assertive_freq": count_words(ab, ASSERTIVE_WORDS) / wc * 1000,
             "llm_topic": int(is_llm_topic(p.get("title"), p.get("keywords"))),
             "contrib_source": p.get("contrib_source")}
        for fam in CLAIM_MARKERS:
            r[f"claim_{fam}_freq"] = claim_count(ab, fam) / wc * 1000
            r[f"claim_{fam}_any"] = int(claim_count(ab, fam) > 0)
        recs.append(r)
    print(f"[records] {len(recs)} papers", flush=True)
    return recs

def r7a(recs):
    import pandas as pd
    import statsmodels.api as sm
    ps = collections.defaultdict(dict)
    with open(f"{V1}/01_split/per_sample_merged.csv") as f:
        for r in csv.DictReader(f):
            if r.get("split") == "test":
                ps[r["model"]][r["id"]] = r
    base = pd.DataFrame(recs)
    base = base[base["split"] == "test"].set_index("id")
    base["log_fulltext_words"] = np.log1p(base["fulltext_words"])
    base["vy"] = base["venue"] + "_" + base["year"].astype(str)
    out = []
    for model in MODEL_ORDER:
        sc = ps.get(model, {})
        for task, met in [("abs", "rougeL"), ("abs", "bertscore"),
                          ("contrib", "rougeL"), ("tldr", "rougeL")]:
            for pop, psel in (("NeurIPS_ICLR_test",
                               lambda d: d["venue"].isin(ERA_VENUES)),
                              ("all_test", lambda d: d["venue"].notna())):
                for srcname, ssel in (("ALL", None),
                                      ("rule_validated", "rule_validated"),
                                      ("llm_generated", "llm_generated")):
                    if task != "contrib" and srcname != "ALL":
                        continue
                    d = base[psel(base)].copy()
                    if ssel:
                        d = d[d["contrib_source"] == ssel]
                    y = []
                    keep = []
                    for pid in d.index:
                        row = sc.get(pid)
                        if not row:
                            continue
                        try:
                            v = float(row[f"{task}_{met}"])
                        except (ValueError, KeyError, TypeError):
                            continue
                        y.append(v); keep.append(pid)
                    if len(keep) < 200:
                        continue
                    d = d.loc[keep]
                    d["_y"] = y
                    X = pd.DataFrame(index=d.index)
                    X["formulaic_freq"] = d["formulaic_freq"].astype(float)
                    X["hedging_freq"] = d["hedging_freq"].astype(float)
                    X["log_fulltext_words"] = d["log_fulltext_words"].astype(float)
                    dm = pd.get_dummies(d["vy"], prefix="vy", drop_first=True)
                    X = sm.add_constant(pd.concat([X, dm.astype(float)], axis=1))
                    m = sm.OLS(d["_y"].astype(float), X).fit(cov_type="HC3")
                    ci = m.conf_int()
                    for term in ("formulaic_freq", "hedging_freq"):
                        out.append({"model": model, "task": task, "metric": met,
                                    "population": pop, "contrib_source": srcname,
                                    "term": term, "n": int(m.nobs),
                                    "coef": m.params[term], "se": m.bse[term],
                                    "p": m.pvalues[term],
                                    "ci_lo": ci.loc[term, 0], "ci_hi": ci.loc[term, 1],
                                    "r2": m.rsquared, "cov": "HC3",
                                    "fixed_effects": "venue x year"})
                    if task == "abs" and met == "rougeL" and pop == "NeurIPS_ICLR_test":
                        print(f"  {model:<28}n={int(m.nobs):<5}"
                              f"formulaic={m.params['formulaic_freq']:+.5f} "
                              f"[{ci.loc['formulaic_freq',0]:+.5f},"
                              f"{ci.loc['formulaic_freq',1]:+.5f}]  "
                              f"hedging={m.params['hedging_freq']:+.5f} "
                              f"[{ci.loc['hedging_freq',0]:+.5f},"
                              f"{ci.loc['hedging_freq',1]:+.5f}]  R2={m.rsquared:.4f}",
                              flush=True)
    with open(f"{OUT}/r7a_style_vs_score.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"[write] {len(out)} rows -> {OUT}/r7a_style_vs_score.csv", flush=True)

def r7bc(recs):
    sel = [r for r in recs if r["venue"] in ERA_VENUES and r["decision"] == "accepted"]
    print(f"[r7bc] NeurIPS+ICLR accepted: {len(sel)}", flush=True)
    share = []
    for venue in ("NeurIPS_ICLR", "NeurIPS", "ICLR"):
        g = sel if venue == "NeurIPS_ICLR" else [r for r in sel if r["venue"] == venue]
        for era in ("pre", "post"):
            h = [r for r in g if r["era"] == era]
            if not h:
                continue
            k = sum(r["llm_topic"] for r in h)
            m, lo, hi = clopper_pearson(k, len(h))
            share.append({"group": venue, "era": era, "n_papers": len(h),
                          "n_llm_topic": k, "share": m, "ci_lo": lo, "ci_hi": hi})
            print(f"  llm_topic share {venue:<14}{era:<5}{k}/{len(h)} = "
                  f"{m*100:.2f}% [{lo*100:.2f}, {hi*100:.2f}]", flush=True)
        for y in sorted({r["year"] for r in g}):
            h = [r for r in g if r["year"] == y]
            k = sum(r["llm_topic"] for r in h)
            m, lo, hi = clopper_pearson(k, len(h))
            share.append({"group": f"{venue}_{y}", "era": "", "n_papers": len(h),
                          "n_llm_topic": k, "share": m, "ci_lo": lo, "ci_hi": hi})
    with open(f"{OUT}/r7b_llm_topic_share.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(share[0])); w.writeheader(); w.writerows(share)

    outcomes = ["formulaic_freq", "hedging_freq", "assertive_freq"] + \
               [f"claim_{f}_freq" for f in CLAIM_MARKERS]
    rows = []
    for stratum, ssel in (("llm_topic", lambda r: r["llm_topic"] == 1),
                          ("not_llm_topic", lambda r: r["llm_topic"] == 0),
                          ("all", lambda r: True)):
        for venue in ("NeurIPS_ICLR", "NeurIPS", "ICLR"):
            g = [r for r in sel if ssel(r)
                 and (venue == "NeurIPS_ICLR" or r["venue"] == venue)]
            pre = [r for r in g if r["era"] == "pre"]
            post = [r for r in g if r["era"] == "post"]
            if len(pre) < 30 or len(post) < 30:
                continue
            for oc in outcomes:
                a = [r[oc] for r in post]; b = [r[oc] for r in pre]
                rr, lo, hi, na, nb = rate_ratio_ci(a, b)
                d, dlo, dhi, _, _ = unpaired_delta_ci(a, b)
                U, p, rb = mannwhitney_rank_biserial(a, b)
                rows.append({"stratum": stratum, "group": venue, "outcome": oc,
                             "n_pre": nb, "n_post": na,
                             "pre": float(np.mean(b)), "post": float(np.mean(a)),
                             "delta": d, "delta_lo": dlo, "delta_hi": dhi,
                             "rate_ratio": rr, "rr_lo": lo, "rr_hi": hi,
                             "mannwhitney_U": U, "p": p, "rank_biserial_r": rb})
                if venue == "NeurIPS_ICLR":
                    print(f"  {stratum:<14}{oc:<22}RR={rr:.3f} [{lo:.3f}, {hi:.3f}] "
                          f"r_rb={rb:+.4f} n={nb}/{na}", flush=True)
    with open(f"{OUT}/r7bc_era_by_topic_and_claims.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r7bc_era_by_topic_and_claims.csv",
          flush=True)
    json.dump({"llm_topic_keywords": LLM_TOPIC_KEYWORDS,
               "llm_topic_match_rule": "title + author keywords, case-insensitive, "
                                       "word boundary, optional trailing s, "
                                       "space or hyphen inside multiword terms",
               "claim_markers": {k: (v if isinstance(v, list) else v)
                                 for k, v in CLAIM_MARKERS.items()},
               "claim_match_rule": "lowercased substring count; a trailing * is a "
                                   "word-prefix match \\b<stem>\\w*; quantified is the "
                                   "CONFIG regex applied to the original-case text",
               "population": "NeurIPS + ICLR, accepted only; post-era papers with no "
                             "decision record are accepted by construction "
                             "(v2/A1_decisions/composition.csv)",
               "seed": SEED_NEW},
              open(f"{OUT}/r7_run_config.json", "w"), indent=2)

if __name__ == "__main__":
    t0 = time.time()
    recs = build()
    print("=== R7a style vs score (Abstract ROUGE-L, NeurIPS+ICLR test) ===", flush=True)
    r7a(recs)
    print("=== R7b/c topic and claim markers ===", flush=True)
    r7bc(recs)
    print(f"[done] {time.time()-t0:.0f}s")
