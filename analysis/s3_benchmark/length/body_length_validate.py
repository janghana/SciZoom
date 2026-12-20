import collections, csv, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import SEED_NEW, clopper_pearson

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R9_body_length"
REF_RE = re.compile(r"\n\s*(references|REFERENCES|Bibliography|BIBLIOGRAPHY)\s*\n")
APP_RE = re.compile(r"\n\s*(appendix|APPENDIX|Appendices|A\s+APPENDIX|"
                    r"A\.\s*APPENDIX|Supplementary|SUPPLEMENTARY)")
YEAR = re.compile(r"\b(19|20)\d\d\b")
ETAL = re.compile(r"et\s+al", re.IGNORECASE)
N_SAMPLE = 60

def dens(t):
    w = max(len(t.split()), 1)
    return (len(YEAR.findall(t)) / w * 1000, len(ETAL.findall(t)) / w * 1000)

def main():
    from common.corpus import load_corpus, load_split
    corpus = load_corpus(with_text=True)
    split = load_split()
    rng = random.Random(SEED_NEW)
    by = collections.defaultdict(list)
    for p in corpus:
        by[p["venue"]].append(p)
    sample = []
    for v in sorted(by):
        g = sorted(by[v], key=lambda x: x["id"])
        rng.shuffle(g)
        sample += g[: max(1, round(N_SAMPLE * len(by[v]) / len(corpus)))]
    rng.shuffle(sample)
    sample = sample[:N_SAMPLE]
    print(f"[sample] {len(sample)} papers, venue-proportional, seed {SEED_NEW}",
          flush=True)

    rows = []
    for p in sample:
        t = p.get("full_text") or ""
        mref = REF_RE.search(t); mapp = APP_RE.search(t)
        cuts = [m.start() for m in (mref, mapp) if m]
        cut = min(cuts) if cuts else None
        before = t[max(0, (cut or len(t)) - 3000): (cut or len(t))]
        after = t[(cut or len(t)):(cut or len(t)) + 3000]
        yb, eb = dens(before)
        ya, ea = dens(after)
        tail = t[int(len(t) * 0.8):]
        yt, et = dens(tail)
        rows.append({
            "id": p["id"], "venue": p["venue"], "year": p["year"],
            "split": split.get(p["id"], ""),
            "ref_found": bool(mref), "appendix_found": bool(mapp),
            "cut_found": cut is not None,
            "cut_at_frac": round(cut / len(t), 4) if cut and len(t) else "",
            "heading_matched": (t[cut:cut + 60].strip().replace("\n", " ")
                                if cut is not None else ""),
            "year_per1k_before_cut": round(yb, 2), "year_per1k_after_cut": round(ya, 2),
            "etal_per1k_before_cut": round(eb, 2), "etal_per1k_after_cut": round(ea, 2),
            "year_per1k_last_fifth": round(yt, 2),
            "etal_per1k_last_fifth": round(et, 2),
            "context_200_chars_after_cut": (t[(cut or len(t)):(cut or len(t)) + 200]
                                            .replace("\n", " ")),
        })
    with open(f"{OUT}/r9_heuristic_validation_sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r9_heuristic_validation_sample.csv",
          flush=True)

    found = [r for r in rows if r["cut_found"]]
    miss = [r for r in rows if not r["cut_found"]]
    summ = {"n_sample": len(rows), "n_cut_found": len(found), "n_no_heading": len(miss)}
    if found:
        summ["cut_found_year_per1k_before"] = float(np.mean(
            [r["year_per1k_before_cut"] for r in found]))
        summ["cut_found_year_per1k_after"] = float(np.mean(
            [r["year_per1k_after_cut"] for r in found]))
        summ["cut_found_etal_per1k_before"] = float(np.mean(
            [r["etal_per1k_before_cut"] for r in found]))
        summ["cut_found_etal_per1k_after"] = float(np.mean(
            [r["etal_per1k_after_cut"] for r in found]))
        k = sum(1 for r in found
                if r["year_per1k_after_cut"] > r["year_per1k_before_cut"])
        m, lo, hi = clopper_pearson(k, len(found))
        summ["share_of_cuts_where_year_density_rises"] = [m, lo, hi]
        summ["mean_cut_position_as_fraction_of_text"] = float(np.mean(
            [r["cut_at_frac"] for r in found if r["cut_at_frac"] != ""]))
    if miss:
        summ["no_heading_year_per1k_last_fifth"] = float(np.mean(
            [r["year_per1k_last_fifth"] for r in miss]))
        summ["no_heading_etal_per1k_last_fifth"] = float(np.mean(
            [r["etal_per1k_last_fifth"] for r in miss]))
        if found:
            thr_y = float(np.mean([r["year_per1k_after_cut"] for r in found])) / 2
            k = sum(1 for r in miss if r["year_per1k_last_fifth"] >= thr_y)
            m, lo, hi = clopper_pearson(k, len(miss))
            summ["no_heading_but_bibliography_like_tail"] = [m, lo, hi]
            summ["threshold_used_half_the_mean_after_cut_density"] = thr_y
    json.dump(summ, open(f"{OUT}/r9_heuristic_validation_summary.json", "w"), indent=2)
    for k, v in summ.items():
        print(f"  {k}: {v}", flush=True)

if __name__ == "__main__":
    main()
