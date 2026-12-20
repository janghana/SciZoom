import csv, json, os, sys

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R2_human_eval"
SRC = f"{OUT}/r2a_partially_supported_items.csv"
DST = f"{OUT}/r2c_error_analysis.csv"

TYPES = {
    "overstated_claim":
        "the paper supports a weaker, narrower or more hedged version of the item; the "
        "item strengthens, generalises or reframes it",
    "wrong_name":
        "the item names a dataset, method, loss or benchmark differently from the paper",
    "numeric_mismatch":
        "a quantity in the item differs from the quantity the paper states",
    "preview_limited":
        "the memo attributes the partial rating to the claim not being findable in the "
        "10,000-character source preview the annotator was shown, not to a conflict with "
        "the paper",
    "claim_absent_from_paper":
        "the item asserts something with no counterpart anywhere in the shown paper text",
    "unclear":
        "neither memo says enough about this item to assign a type",
}

LABEL = {
 ("-TSe5o7STVR", 3): ("overstated_claim", "A",
   "C3 claims 'improved training efficiency' which is not explicitly highlighted as a "
   "contribution in the paper", ""),
 ("9SYczU3Qgm", 3): ("overstated_claim", "A",
   "the claim about 'inherently dependent on the current state' slightly overstates; MFM "
   "conditions on the initial population embedding, not the current evolving state", ""),
 ("B1xwv1StvS", 2): ("wrong_name", "both",
   "C2 refers to 'Hierarchical-CIFAR' but the paper calls it 'CIFAR-Hard' - this is a "
   "naming inaccuracy", "both annotators rated P and both name the same cause"),
 ("BkeaxAEKvB", 3): ("wrong_name", "A",
   "C4 claims 'superior performance on ANN-Benchmarks' but the paper mentions Glove100 as "
   "the main benchmark, and ... ANN-Benchmarks is mentioned only in passing in the related "
   "work section", "the benchmark the item names is not the one the paper evaluates on"),
 ("BkeaxAEKvB", 4): ("claim_absent_from_paper", "both",
   "C4 mentions releasing open-source code but this is not mentioned in the paper text "
   "(paper is under review at ICLR and mentions no code release). This is likely a minor "
   "hallucination", "the only row where a memo uses the word hallucination"),
 ("Bkl8YR4YDB", 2): ("numeric_mismatch", "both",
   "C2 states BLEU 32.3 and +3.2 improvement, but the paper text says 32.2 and +3.1. This "
   "is a minor numerical inaccuracy", ""),
 ("Bkl8YR4YDB", 4): ("overstated_claim", "A",
   "C5 claims 'establishing a new benchmark' which is somewhat overstated for a paper under "
   "review", ""),
 ("F3Ds71Xgo1", 1): ("preview_limited", "both",
   "the specific 1-5% over state-of-the-art is not clearly stated in the available text "
   "/ the exact '1-5%' over SOTA figure is not explicitly found in the preview",
   "both memos point at the preview rather than at a conflict"),
 ("HSJOt2hyDf", 2): ("overstated_claim", "A",
   "framing this specifically as 'robustness to suboptimal local minima' as a separate "
   "theoretical contribution slightly overstates what the paper proves. The paper's main "
   "theoretical result is the approximation ratio guarantee", ""),
 ("HV85SiyrsV", 1): ("preview_limited", "A",
   "C2's specific complexity claim cannot be fully verified from the text preview but the "
   "general direction is correct", ""),
 ("KPLf9FhwEqZ", 4): ("overstated_claim", "both",
   "calling it a 'powerful alternative' with broad claims about 'accurate uncertainty "
   "quantification' slightly overstates what the paper demonstrates", ""),
 ("Mlo2kM11ZB", 3): ("numeric_mismatch", "B",
   "the paper states '2.47x speedup for ResNet-50 and 6.26x speedup for BERT-Base on 64 "
   "GPUs'. The numbers are slightly inflated/rounded up (6.26 -> 6.3, 2.47 -> 2.5)",
   "annotator A rated this S and read the same rounding as matching"),
 ("OMNB1G5xzd4", 1): ("numeric_mismatch", "both",
   "C2 claims 'as little as 50 seconds of real-time system interaction' but the paper "
   "actually states '100 seconds of simulated system time (equivalent to 5000 steps).' "
   "This is a factual inaccuracy - the contribution halves the actual number stated in the "
   "paper", "the largest numeric gap in the set, a factor of two"),
 ("QZd3rvlP76", 1): ("preview_limited", "A",
   "C1 mentions 'Jacobi polynomials with specific weight functions' but the available text "
   "does not mention Jacobi polynomials specifically - it discusses matrix polynomials and "
   "PageRank properties", "annotator B found the same term supported; the published "
   "report lists this row as a preview-coverage disagreement"),
 ("QqWqFLbllZh", 4): ("overstated_claim", "A",
   "C5 claims feature magnitude is validated as 'reliable and efficient indicator' which is "
   "supported but slightly overstated as a standalone contribution", ""),
 ("RkOT8rAmRR", 3): ("overstated_claim", "A",
   "The claim of no simplifying assumptions is somewhat overstated", "the memo lists the "
   "pretrained pose estimator, the proxy character and the meta-PD controller as the "
   "assumptions the item denies"),
 ("Skg5r1BFvB", 4): ("overstated_claim", "A",
   "'minimal retraining' is not explicitly stated; the paper talks about transfer to unseen "
   "environments after training", ""),
 ("TC1sQg5z0T", 2): ("preview_limited", "A",
   "C2 claims '40% improvement in human take-over cost' which is not stated in the "
   "available paper text ... the specific 40% figure cannot be verified",
   "annotator B found the 40% figure explicitly in the abstract"),
 ("bGVZ6_u08Jy", 0): ("overstated_claim", "B",
   "C0 claims UNISOFT is 'necessary and sufficient' for constant regret, but the paper "
   "states it is a 'necessary condition' ... and shows sufficiency separately ... for "
   "specific settings", ""),
 ("bGVZ6_u08Jy", 4): ("overstated_claim", "A",
   "the phrasing 'must support polynomial sample complexity' is somewhat of a "
   "simplification of the nuanced discussion about necessary and sufficient conditions", ""),
 ("dw9H08UxJb", 2): ("wrong_name", "both",
   "C2 mentions MoGE but the paper actually calls it Mixture-of-GAL-Experts (MoGE) combined "
   "with GAL (Gradient Adaptive LoRA), which is slightly more nuanced than just "
   "'mixture-of-experts architecture'", ""),
 ("dw9H08UxJb", 3): ("overstated_claim", "both",
   "C4 claims 'state-of-the-art on 13 out of 16 tasks' but the paper says 'significant "
   "improvements across 13 tasks simultaneously' which does not necessarily mean SOTA on "
   "all 13 vs other methods", ""),
 ("fT1RkAgrC3", 1): ("wrong_name", "B",
   "C1 calls it 'tensor constraint loss' while the paper uses 'high-order tensor alignment "
   "losses' - close but slightly rephrased in a way that could be misleading",
   "annotator A rated this S"),
 ("g2AAvmBwkS", 2): ("overstated_claim", "A",
   "calling it 'detailed microscale atmospheric dynamics' is a slight overstatement of what "
   "is demonstrated in the text preview. The paper describes wind retrieval as a secondary "
   "inference-time capability, not a primary contribution", ""),
 ("gGmccVXoy2", 2): ("preview_limited", "A",
   "the paper mentions 'improvement in gold book recall ...' without specifying the exact 6% "
   "figure in the available text. The exact number cannot be verified from the preview",
   "annotator B found the 6% figure explicitly in the abstract"),
 ("r1gdj2EKPB", 4): ("overstated_claim", "both",
   "the paper only briefly mentions fairness across tasks and disease diagnosis as an "
   "example of order-sensitivity concern, but does not frame the entire contribution around "
   "real-world domains. This slightly overstates the practical applicability claim", ""),
 ("rJgCOySYwH", 1): ("overstated_claim", "both",
   "the specific terms 'fixed points' and 'strong equivalence' are not found in the text; "
   "this is a reasonable but slightly embellished interpretation",
   "memo A additionally notes the item says 'on different tasks' while the paper trains "
   "identical networks from different initialisations, so this row carries a second, "
   "factual mis-description alongside the embellishment"),
}

def main():
    rows = list(csv.DictReader(open(SRC)))
    assert len(rows) == 27, len(rows)
    if os.path.exists(DST):
        raise SystemExit(f"{DST} already exists; not overwriting")
    out = []
    for r in rows:
        key = (r["paper_id"], int(r["item_idx"]))
        t, src, quote, note = LABEL.get(key, ("unclear", "", "", "no memo text addresses this item"))
        out.append({
            "paper_id": r["paper_id"], "title": r["title"], "item_idx": r["item_idx"],
            "item_text": r["item_text"],
            "label_A": r["label_A"], "label_B": r["label_B"],
            "annotators_agree": int(r["label_A"] == r["label_B"]),
            "minicheck_label": r["minicheck_label"],
            "minicheck_support_prob": r["minicheck_support_prob"],
            "error_type": t, "type_definition": TYPES[t],
            "evidence_from_memo": src, "evidence_quote": quote, "note": note,
            "memo_A": r["memo_A"], "memo_B": r["memo_B"],
        })
    cols = list(out[0])
    with open(DST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)
    print(f"[write] {len(out)} rows -> {DST}", flush=True)

    import collections
    cnt = collections.Counter(r["error_type"] for r in out)
    print(f"\n{'type':<26}{'n':>4}  {'agree':>6}  {'MiniCheck says unsupported':>28}")
    for t, _ in TYPES.items():
        sel = [r for r in out if r["error_type"] == t]
        if not sel and t != "unclear":
            continue
        ag = sum(r["annotators_agree"] for r in sel)
        mc = sum(1 for r in sel if r["minicheck_label"] == "0")
        print(f"{t:<26}{len(sel):>4}  {ag:>6}  {mc:>28}")
    print(f"{'TOTAL':<26}{len(out):>4}  "
          f"{sum(r['annotators_agree'] for r in out):>6}  "
          f"{sum(1 for r in out if r['minicheck_label'] == '0'):>28}")
    json.dump({"n_items": len(out), "types": TYPES,
               "counts": dict(cnt),
               "n_both_annotators_P": sum(r["annotators_agree"] for r in out),
               "n_minicheck_unsupported": sum(1 for r in out
                                              if r["minicheck_label"] == "0"),
               "n_unique_papers": len({r["paper_id"] for r in out}),
               "memo_level": "paper-level, one per annotator; rows matched to memo text "
                             "by the quoted phrase because the C-numbering in the memos "
                             "is inconsistent",
               "source": os.path.basename(SRC)},
              open(f"{OUT}/r2c_error_analysis_summary.json", "w"), indent=2)
    print(f"[write] -> {OUT}/r2c_error_analysis_summary.json")

if __name__ == "__main__":
    main()
