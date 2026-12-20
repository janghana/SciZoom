import collections, csv, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import mean_ci

SZ = os.environ.get("SCIZOOM_ROOT", ".")
V1 = f"{SZ}/NAACL2026/v1"
OUT = f"{SZ}/ACL_rebuttal_Oct/R9_body_length"
os.makedirs(OUT, exist_ok=True)

REF_RE = re.compile(r"\n\s*(references|REFERENCES|Bibliography|BIBLIOGRAPHY)\s*\n")
APP_RE = re.compile(r"\n\s*(appendix|APPENDIX|Appendices|A\s+APPENDIX|"
                    r"A\.\s*APPENDIX|Supplementary|SUPPLEMENTARY)")

PAPER_TABLE2 = {"NeurIPS": 12712, "ICLR": 11425, "ICML": 13871, "EMNLP": 9212,
                "ALL": 12263}
PAPER_TARGETS = {"abstract": 177, "contrib": 112, "tldr": 20}

def main():
    from common.corpus import load_corpus, load_split
    t0 = time.time()
    corpus = load_corpus(with_text=True)
    split = load_split()
    print(f"[load] {len(corpus)} papers, {time.time()-t0:.0f}s", flush=True)

    recs = []
    for p in corpus:
        t = p.get("full_text") or ""
        mref = REF_RE.search(t)
        mapp = APP_RE.search(t)
        cuts = [m.start() for m in (mref, mapp) if m]
        cut = min(cuts) if cuts else None
        body = t[:cut] if cut is not None else t
        recs.append({
            "id": p["id"], "venue": p["venue"], "year": p["year"], "era": p["era"],
            "split": split.get(p["id"], ""),
            "full_words": len(t.split()), "body_words": len(body.split()),
            "ref_found": bool(mref), "appendix_found": bool(mapp),
            "cut_found": cut is not None,
            "abstract_words": len((p.get("abstract") or "").split()),
            "contrib_words": len(" ".join(str(x) for x in
                                          (p.get("contributions") or [])).split()),
            "tldr_words": len((p.get("tldr") or "").split()) if p.get("tldr") else 0,
        })
    with open(f"{OUT}/r9_per_paper.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)
    print(f"[write] {len(recs)} rows -> {OUT}/r9_per_paper.csv", flush=True)

    rows = []
    def block(name, sel, pop):
        g = [r for r in recs if sel(r)]
        if not g:
            return
        fw = [r["full_words"] for r in g]
        bw = [r["body_words"] for r in g]
        fm, flo, fhi, _ = mean_ci(fw)
        bm, blo, bhi, _ = mean_ci(bw)
        row = {"population": pop, "group": name, "n": len(g),
               "full_words_mean": fm, "full_words_lo": flo, "full_words_hi": fhi,
               "full_words_median": float(np.median(fw)),
               "body_words_mean": bm, "body_words_lo": blo, "body_words_hi": bhi,
               "body_words_median": float(np.median(bw)),
               "body_share_mean": bm / fm if fm else "",
               "pct_ref_found": float(np.mean([r["ref_found"] for r in g]) * 100),
               "pct_appendix_found": float(np.mean([r["appendix_found"] for r in g]) * 100),
               "pct_any_cut": float(np.mean([r["cut_found"] for r in g]) * 100)}
        for tk, col in (("abstract", "abstract_words"), ("contrib", "contrib_words"),
                        ("tldr", "tldr_words")):
            v = [r[col] for r in g if r[col] > 0]
            if not v:
                continue
            tm = float(np.mean(v))
            row[f"{tk}_words_mean"] = tm
            row[f"ratio_full_over_{tk}"] = fm / tm if tm else ""
            row[f"ratio_body_over_{tk}"] = bm / tm if tm else ""
        rows.append(row)
        print(f"  {pop:<12}{name:<18}n={len(g):<6}full={fm:8.1f}  body={bm:8.1f}  "
              f"share={bm/fm*100:5.1f}%  ref_found={row['pct_ref_found']:5.1f}%",
              flush=True)

    print("=== test split first ===", flush=True)
    block("all", lambda r: r["split"] == "test", "test")
    for v in ("NeurIPS", "ICLR", "ICML", "EMNLP"):
        block(v, lambda r, v=v: r["split"] == "test" and r["venue"] == v, "test")
    print("=== whole corpus ===", flush=True)
    block("all", lambda r: True, "corpus")
    for v in ("NeurIPS", "ICLR", "ICML", "EMNLP"):
        block(v, lambda r, v=v: r["venue"] == v, "corpus")
    for v in ("NeurIPS", "ICLR", "ICML", "EMNLP"):
        for y in sorted({r["year"] for r in recs if r["venue"] == v}):
            block(f"{v}_{y}", lambda r, v=v, y=y: r["venue"] == v and r["year"] == y,
                  "corpus")
    for e in ("pre", "post"):
        block(f"era_{e}", lambda r, e=e: r["era"] == e, "corpus")

    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(f"{OUT}/r9_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r9_summary.csv", flush=True)

    corpus_all = [r for r in rows if r["population"] == "corpus" and r["group"] == "all"][0]
    json.dump({
        "grobid": "not run: no Java runtime on the box (`java` not found) and the "
                  "original PDFs are not retained -- only pdf_url. "
                  "SciZoom/pre_analysis/pdfs_iclr2023/ holds 7 files.",
        "code_evidence": {
            "script": "SciZoom/scripts/clean_text.py",
            "transformations": "only find_abstract_in_text / remove_abstract_section "
                               "(window_size=500); result recorded per paper in "
                               "_cleaning_method and _chars_removed",
            "stripping": "no reference-stripping step and no appendix-stripping step "
                         "exist in the script, so full_text retains the bibliography "
                         "and any appendices",
            "already_stated_in_v4": "main.tex line 298 and line 154 say the bibliography "
                                    "and appendices remain in the stored text and that "
                                    "lengths and compression ratios are measured over it",
        },
        "heuristic": {
            "cut": "first match of REF_RE or APP_RE, whichever comes first, verbatim "
                   "from v1/code/wp3_corpus_diag.py",
            "reliability": "a references heading is found in only "
                           f"{corpus_all['pct_ref_found']:.1f}% of papers overall and the "
                           "rate differs by era (v1 wp3_6_section_summary.csv: 65.7% Pre "
                           "against 21.0% Post), so the body-only numbers below are a "
                           "lower bound on how much is bibliography and appendix, not a "
                           "measurement",
        },
        "paper_values_for_comparison": {"table2_full_paper_words": PAPER_TABLE2,
                                        "table2_target_words": PAPER_TARGETS,
                                        "stated_ratios": "Abstract 70:1, "
                                                         "Contributions 110:1, TL;DR 600:1"},
    }, open(f"{OUT}/r9_status.json", "w"), indent=2)
    print(f"[done] {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
