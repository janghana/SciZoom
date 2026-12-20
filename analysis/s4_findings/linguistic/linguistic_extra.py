import collections, csv, glob, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import (rate_ratio_ci, mannwhitney_rank_biserial, clopper_pearson, SEED_NEW)
from linguistic import (FORMULAIC_PHRASES, HEDGING_WORDS, ASSERTIVE_WORDS,
                           count_phrases, count_words, word_count)

SZ = os.environ.get("SCIZOOM_ROOT", ".")
W = f"{SZ}/ACL_rebuttal_Oct"
OUT = f"{W}/R6_linguistic"
RUN2 = f"{OUT}/run2"
ERA_VENUES = ["NeurIPS", "ICLR"]

def load_lists():
    lists = {}
    pub = [r["ngram"] for r in csv.DictReader(
        open(f"{SZ}/SciZoom/post_analysis/trigram_shifts.csv"))]
    lists["published_whole_corpus"] = pub
    for p in sorted(glob.glob(f"{RUN2}/r6d_selected_on_half_*.csv")):
        base = os.path.basename(p)[:-4].replace("r6d_selected_on_half_", "")
        lists[f"selected_on_{base}"] = [r["ngram"] for r in csv.DictReader(open(p))]
    return lists

def main():
    from common.corpus import load_corpus, load_split
    corpus = load_corpus(with_text=False)
    split = load_split()
    dec = {}
    with open(f"{SZ}/NAACL2026/v2/A1_decisions/decisions.csv") as f:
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
        recs.append({"id": p["id"], "venue": p["venue"], "year": p["year"],
                     "era": p["era"], "abstract": ab, "wc": wc,
                     "decision": dec.get(p["id"],
                                         "accepted" if p["era"] == "post" else "unknown"),
                     "formulaic_n": count_phrases(ab, FORMULAIC_PHRASES),
                     "hedging_n": count_words(ab, HEDGING_WORDS),
                     "assertive_n": count_words(ab, ASSERTIVE_WORDS)})
    print(f"[records] {len(recs)}", flush=True)

    rng = random.Random(SEED_NEW)
    by = collections.defaultdict(list)
    for p in corpus:
        by[(p["venue"], p["year"])].append(p)
    half = {}
    for k in sorted(by):
        g = sorted(by[k], key=lambda x: x["id"])
        rng.shuffle(g)
        for i, x in enumerate(g):
            half[x["id"]] = "A" if i % 2 == 0 else "B"
    for r in recs:
        r["half"] = half.get(r["id"], "")

    lists = load_lists()
    print(f"[lists] {', '.join(f'{k}({len(v)})' for k, v in lists.items())}", flush=True)
    for name, phrases in lists.items():
        for r in recs:
            t = r["abstract"].lower()
            r[f"tri_{name}"] = sum(t.count(ph) for ph in phrases)

    rows = []
    for name in lists:
        for venue in ("all_venues", "NeurIPS_ICLR", "NeurIPS", "ICLR", "ICML", "EMNLP"):
            for ev in ("A", "B"):
                g = [r for r in recs if r["half"] == ev
                     and (venue == "all_venues"
                          or (venue == "NeurIPS_ICLR" and r["venue"] in ERA_VENUES)
                          or r["venue"] == venue)]
                pre = [r[f"tri_{name}"] / r["wc"] * 1000 for r in g if r["era"] == "pre"]
                post = [r[f"tri_{name}"] / r["wc"] * 1000 for r in g if r["era"] == "post"]
                if len(pre) < 30 or len(post) < 30:
                    continue
                rr, lo, hi, na, nb = rate_ratio_ci(post, pre)
                U, p, rb = mannwhitney_rank_biserial(post, pre)
                sel_half = ("whole_corpus" if name.startswith("published")
                            else name.split("_")[2])
                rows.append({"phrase_list": name, "selection_half": sel_half,
                             "venue": venue, "evaluation_half": ev,
                             "in_sample": sel_half in ("whole_corpus", ev),
                             "n_phrases": len(lists[name]), "n_pre": nb, "n_post": na,
                             "pre_per1k": float(np.mean(pre)),
                             "post_per1k": float(np.mean(post)),
                             "rate_ratio": rr, "rr_lo": lo, "rr_hi": hi,
                             "rank_biserial_r": rb, "p": p})
    with open(f"{OUT}/r6d_splithalf_by_venue.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r6d_splithalf_by_venue.csv", flush=True)
    print("  held-out rows only (in_sample = False):", flush=True)
    for r in rows:
        if not r["in_sample"] and r["venue"] in ("all_venues", "NeurIPS", "ICLR"):
            print(f"    {r['phrase_list']:<28}{r['venue']:<14}eval={r['evaluation_half']}"
                  f"  RR={r['rate_ratio']:6.3f} [{r['rr_lo']:.3f}, {r['rr_hi']:.3f}]"
                  f"  r_rb={r['rank_biserial_r']:+.4f}", flush=True)

    zrows = []
    MEAS = ([("formulaic_35", "formulaic_n"), ("hedging_36", "hedging_n"),
             ("assertive_30", "assertive_n")]
            + [(f"trigrams_{k}", f"tri_{k}") for k in lists])
    for label, col in MEAS:
        for scope, sel in (("all_submissions", lambda r: True),
                           ("accepted_only", lambda r: r["decision"] == "accepted")):
            for venue in ("all_venues", "NeurIPS_ICLR", "NeurIPS", "ICLR", "ICML",
                          "EMNLP"):
                for era in ("pre", "post"):
                    g = [r for r in recs if sel(r) and r["era"] == era
                         and (venue == "all_venues"
                              or (venue == "NeurIPS_ICLR" and r["venue"] in ERA_VENUES)
                              or r["venue"] == venue)]
                    if len(g) < 30:
                        continue
                    k = sum(1 for r in g if r[col] == 0)
                    m, lo, hi = clopper_pearson(k, len(g))
                    zrows.append({"measure": label, "scope": scope, "venue": venue,
                                  "era": era, "n_papers": len(g), "n_zero": k,
                                  "share_zero": m, "ci_lo": lo, "ci_hi": hi,
                                  "mean_count": float(np.mean([r[col] for r in g])),
                                  "median_count": float(np.median([r[col] for r in g]))})
    with open(f"{OUT}/r6_zero_occurrence_share.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(zrows[0])); w.writeheader(); w.writerows(zrows)
    print(f"[write] {len(zrows)} rows -> {OUT}/r6_zero_occurrence_share.csv", flush=True)
    print("  NeurIPS+ICLR, all submissions:", flush=True)
    for r in zrows:
        if r["venue"] == "NeurIPS_ICLR" and r["scope"] == "all_submissions":
            print(f"    {r['measure']:<34}{r['era']:<6}n={r['n_papers']:<7}"
                  f"zero={r['share_zero']*100:6.2f}% [{r['ci_lo']*100:.2f}, "
                  f"{r['ci_hi']*100:.2f}]  mean={r['mean_count']:.3f} "
                  f"median={r['median_count']:.1f}", flush=True)

if __name__ == "__main__":
    main()
