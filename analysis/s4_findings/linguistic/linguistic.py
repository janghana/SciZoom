import collections, csv, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import (mean_ci, unpaired_delta_ci, rate_ratio_ci,
                 mannwhitney_rank_biserial, SEED_NEW)

SZ = os.environ.get("SCIZOOM_ROOT", ".")
V1, V2 = f"{SZ}/NAACL2026/v1", f"{SZ}/NAACL2026/v2"
OUT = f"{SZ}/ACL_rebuttal_Oct/R6_linguistic"
os.makedirs(OUT, exist_ok=True)
ERA_VENUES = ["NeurIPS", "ICLR"]

FORMULAIC_PHRASES = [
    "delves into", "showcasing", "underscores", "leveraging",
    "a testament to", "a comprehensive", "in summary",
    "intricate", "pivotal", "noteworthy", "groundbreaking",
    "innovative", "holistic", "multifaceted", "commendable",
    "meticulous", "notably", "aligns with", "tapestry",
    "landscape", "realm", "encompasses", "in light of",
    "it is worth noting", "in the context of", "on the other hand",
    "plays a crucial role", "serves as a", "shed light on",
    "it is important to note", "a wide range of",
    "opens up new avenues", "paving the way",
    "offers valuable insights", "nuanced",
]
HEDGING_WORDS = [
    "may", "might", "could", "would", "should",
    "possibly", "perhaps", "probably", "likely",
    "suggest", "suggests", "suggested",
    "indicate", "indicates", "indicated",
    "appear", "appears", "appeared",
    "seem", "seems", "seemed",
    "tend", "tends", "tended",
    "approximately", "roughly", "about",
    "somewhat", "relatively", "fairly",
    "to some extent", "in part",
    "it is possible that", "it seems that",
    "it appears that", "it is likely that",
]
ASSERTIVE_WORDS = [
    "clearly", "obviously", "certainly", "definitely", "undoubtedly",
    "demonstrate", "demonstrates", "demonstrated",
    "prove", "proves", "proved", "proven",
    "establish", "establishes", "established",
    "confirm", "confirms", "confirmed",
    "show", "shows", "showed", "shown",
    "achieve", "achieves", "achieved",
    "outperform", "outperforms", "outperformed",
    "significantly", "substantially",
]

def count_phrases(text, phrase_list):
    text_lower = text.lower()
    return sum(text_lower.count(phrase) for phrase in phrase_list)

def count_words(text, word_list):
    text_lower = text.lower()
    total = 0
    for word in word_list:
        if ' ' in word:
            total += text_lower.count(word)
        else:
            total += len(re.findall(r'\b' + re.escape(word) + r'\b', text_lower))
    return total

def word_count(text):
    return len(text.split())

OUTCOMES = ["formulaic_freq", "hedging_freq", "assertive_freq"]

def build_records():
    from common.corpus import load_corpus, load_split
    corpus = load_corpus(with_text=False)
    split = load_split()
    dec = {}
    with open(f"{V2}/A1_decisions/decisions.csv") as f:
        for r in csv.DictReader(f):
            dec[r["id"]] = r["decision"]
    print(f"[decisions] {len(dec)} labelled papers "
          f"({collections.Counter(dec.values())})", flush=True)
    recs, skipped = [], collections.Counter()
    for p in corpus:
        ab = p.get("abstract") or ""
        if not ab or len(ab) < 50:
            skipped["abstract_missing_or_under_50_chars"] += 1
            continue
        wc = word_count(ab)
        if wc < 10:
            skipped["under_10_words"] += 1
            continue
        d = dec.get(p["id"], "accepted" if p["era"] == "post" else "unknown")
        recs.append({
            "id": p["id"], "venue": p["venue"], "year": p["year"], "era": p["era"],
            "split": split.get(p["id"], ""), "decision": d,
            "abstract_words": wc,
            "formulaic_count": count_phrases(ab, FORMULAIC_PHRASES),
            "hedging_count": count_words(ab, HEDGING_WORDS),
            "assertive_count": count_words(ab, ASSERTIVE_WORDS),
            "abstract": ab,
        })
        for k, c in (("formulaic", "formulaic_count"), ("hedging", "hedging_count"),
                     ("assertive", "assertive_count")):
            recs[-1][f"{k}_freq"] = recs[-1][c] / wc * 1000
    print(f"[records] {len(recs)} papers kept, skipped {dict(skipped)}", flush=True)
    return recs

def r6a():
    with open(f"{OUT}/r6a_lexicons.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["list", "index", "entry", "n_tokens", "match_rule"])
        for name, lst, rule in (("formulaic", FORMULAIC_PHRASES,
                                 "case-insensitive substring count, no word boundary"),
                                ("hedging", HEDGING_WORDS,
                                 "single word: \\b<word>\\b on lowercased text; "
                                 "multiword: case-insensitive substring count"),
                                ("assertive", ASSERTIVE_WORDS,
                                 "same as hedging")):
            for i, e in enumerate(lst):
                w.writerow([name, i, e, len(e.split()), rule])
    md = ["# R6a — the lexicons and the counting rules, in full", "",
          "Source: `outputs/task3_4_linguistic.py` (final version), inlined verbatim in",
          "`NAACL2026/v1/code/wp4_language.py` lines 22-60. Nothing here is new.", "",
          f"- formulaic phrases: **{len(FORMULAIC_PHRASES)}** entries",
          f"- hedging terms: **{len(HEDGING_WORDS)}** entries",
          f"- assertive terms: **{len(ASSERTIVE_WORDS)}** entries", "",
          "## Counting rules, as implemented", "",
          "```python",
          "def count_phrases(text, phrase_list):          # formulaic",
          "    text_lower = text.lower()",
          "    return sum(text_lower.count(phrase) for phrase in phrase_list)",
          "",
          "def count_words(text, word_list):              # hedging, assertive",
          "    text_lower = text.lower()",
          "    total = 0",
          "    for word in word_list:",
          "        if ' ' in word:",
          "            total += text_lower.count(word)",
          "        else:",
          "            total += len(re.findall(r'\\b' + re.escape(word) + r'\\b', text_lower))",
          "    return total",
          "",
          "def word_count(text):",
          "    return len(text.split())                   # the per-1,000-word denominator",
          "```", "",
          "- lowercasing only; **no lemmatisation, no stemming, no stop-word removal**",
          "- formulaic matching has **no word boundary**, so `showcasing` also matches",
          "  inside a longer token and `landscape` matches `landscapes`",
          "- hedging single words are matched with `\\b...\\b`; the five multiword hedging",
          "  entries are plain substring counts",
          "- an occurrence is counted once per occurrence, not once per paper",
          "- the unit analysed is the **abstract**, kept only if it exists, is at least 50",
          "  characters long and has at least 10 whitespace tokens",
          "- the rate is `count / len(abstract.split()) * 1000`, and the reported value is",
          "  the **mean of per-paper rates**, not a pooled corpus rate", "",
          "## Provenance of each list", "",
          "| list | attribution in the code | selection procedure recoverable from the tree |",
          "|---|---|---|",
          "| formulaic (35) | `# Formulaic phrases associated with LLM-generated text (from Liang et al. 2024)` | **no.** No script selects it. `SciZoom/post_analysis/liang_words_analysis.csv` holds a 31-single-word list with this corpus's Pre/Post ratios and 14 of the 35 entries appear in it; the other 21 are multiword phrases a single-word list cannot contain. The list looks hand-assembled. |",
          "| hedging (36) | `# Hedging words (Hyland 1998, \"Hedging in Scientific Research Articles\")` | **no.** No script selects it. |",
          "| assertive (30) | `# Assertive words (for Major 5 defense)` | **no.** |",
          "",
          "Whether the 35 and 36 entries are verbatim subsets of those two sources could",
          "not be checked, because neither source is in the tree.", "",
          "## The trigram list is a different object and is corpus-selected", "",
          "`SciZoom/post_analysis/trigram_shifts.csv` (100 trigrams, the basis of v4",
          "Table 8) **is** selected from this corpus. Procedure, from",
          "`SciZoom/post_analysis/scizoom_advanced_analysis_v3.ipynb`:", "",
          "1. `get_ngram_frequencies(df_pre['full_text'], n=3, top_k=3000)` and the same",
          "   for Post: `nltk.word_tokenize`, lowercased, alphabetic tokens of length >= 2,",
          "   document frequency per 1,000 papers.",
          "2. `analyze_ngram_shift(..., min_freq=5.0)`: keep trigrams whose Pre + Post",
          "   document frequency per 1,000 papers is >= 5; `ratio = post_f / max(pre_f, 0.1)`.",
          "3. `is_topic_specific`: drop any trigram containing one of 13 topic terms",
          "   (`llm, llms, language model, large language, chatgpt, gpt, diffusion, lora,`",
          "   `prompt, instruction, transformer, multimodal, vision language`).",
          "4. rank by `ratio` and take the top.", "",
          "R6d runs that procedure on one random half and measures the selected trigrams",
          "on the other half.", ""]
    open(f"{OUT}/R6a_LEXICONS.md", "w").write("\n".join(md))
    print(f"[write] -> {OUT}/r6a_lexicons.csv and R6a_LEXICONS.md", flush=True)

def r6b(recs):
    rows = []
    for scope, sel in (("all_submissions", lambda r: True),
                       ("accepted_only", lambda r: r["decision"] == "accepted")):
        for venue in ["NeurIPS", "ICLR", "ICML", "EMNLP"]:
            years = sorted({r["year"] for r in recs if r["venue"] == venue})
            for year in years + ["ALL"]:
                g = [r for r in recs if r["venue"] == venue and sel(r)
                     and (year == "ALL" or r["year"] == year)]
                if not g:
                    continue
                row = {"scope": scope, "venue": venue, "year": year,
                       "n_papers": len(g),
                       "era": "/".join(sorted({r["era"] for r in g})),
                       "mean_abstract_words": float(np.mean([r["abstract_words"]
                                                             for r in g]))}
                for oc in OUTCOMES:
                    m, lo, hi, n = mean_ci([r[oc] for r in g])
                    row[oc] = m; row[f"{oc}_lo"] = lo; row[f"{oc}_hi"] = hi
                rows.append(row)
        for venue in ("NeurIPS_ICLR", "all_venues"):
            vs = ERA_VENUES if venue == "NeurIPS_ICLR" else None
            for era in ("pre", "post", "ALL"):
                g = [r for r in recs if sel(r)
                     and (vs is None or r["venue"] in vs)
                     and (era == "ALL" or r["era"] == era)]
                if not g:
                    continue
                row = {"scope": scope, "venue": venue, "year": f"era_{era}",
                       "n_papers": len(g), "era": era,
                       "mean_abstract_words": float(np.mean([r["abstract_words"]
                                                             for r in g]))}
                for oc in OUTCOMES:
                    m, lo, hi, n = mean_ci([r[oc] for r in g])
                    row[oc] = m; row[f"{oc}_lo"] = lo; row[f"{oc}_hi"] = hi
                rows.append(row)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(f"{OUT}/r6b_venue_year.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r6b_venue_year.csv", flush=True)

def r6c(recs):
    rows = []
    groups = [("all_venues", lambda r: True),
              ("NeurIPS_ICLR", lambda r: r["venue"] in ERA_VENUES),
              ("NeurIPS", lambda r: r["venue"] == "NeurIPS"),
              ("ICLR", lambda r: r["venue"] == "ICLR")]
    for scope, acc in (("all_submissions", lambda r: True),
                       ("accepted_only", lambda r: r["decision"] == "accepted")):
        for gname, gsel in groups:
            pre = [r for r in recs if gsel(r) and acc(r) and r["era"] == "pre"]
            post = [r for r in recs if gsel(r) and acc(r) and r["era"] == "post"]
            if not pre or not post:
                continue
            for oc in OUTCOMES:
                a = [r[oc] for r in post]; b = [r[oc] for r in pre]
                d, dlo, dhi, na, nb = unpaired_delta_ci(a, b)
                rr, rlo, rhi, _, _ = rate_ratio_ci(a, b)
                U, p, rb = mannwhitney_rank_biserial(a, b)
                rows.append({"scope": scope, "group": gname, "outcome": oc,
                             "n_pre": nb, "n_post": na,
                             "pre": float(np.mean(b)), "post": float(np.mean(a)),
                             "delta": d, "delta_lo": dlo, "delta_hi": dhi,
                             "rate_ratio": rr, "rr_lo": rlo, "rr_hi": rhi,
                             "mannwhitney_U": U, "p": p,
                             "rank_biserial_r": rb})
                print(f"  {scope:<16}{gname:<14}{oc:<16}RR={rr:.3f} "
                      f"[{rlo:.3f}, {rhi:.3f}]  r_rb={rb:+.4f}  p={p:.3g}", flush=True)
    with open(f"{OUT}/r6c_effect_sizes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {OUT}/r6c_effect_sizes.csv", flush=True)

def r6f(recs):
    rows = []
    cnt = collections.Counter()
    for r in recs:
        cnt[(r["venue"], r["year"], r["era"], r["decision"])] += 1
    with open(f"{OUT}/r6f_decision_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["venue", "year", "era", "decision", "n_papers"])
        for k in sorted(cnt):
            w.writerow(list(k) + [cnt[k]])
    print(f"[write] -> {OUT}/r6f_decision_counts.csv", flush=True)

    acc = {r["id"] for r in recs if r["decision"] == "accepted"}
    ps = collections.defaultdict(list)
    with open(f"{V1}/01_split/per_sample_merged.csv") as f:
        for r in csv.DictReader(f):
            if r.get("split") != "test" or r["venue"] not in ERA_VENUES:
                continue
            ps[r["model"]].append(r)
    out = []
    for model, rs in sorted(ps.items()):
        for basis, sel in (("all_test_NeurIPS_ICLR", lambda r: True),
                           ("accepted_test_NeurIPS_ICLR",
                            lambda r: r["id"] in acc)):
            for task in ("abs", "contrib", "tldr"):
                for met in ("rougeL", "bertscore"):
                    def vals(era):
                        v = []
                        for r in rs:
                            if r["era"] != era or not sel(r):
                                continue
                            try:
                                v.append(float(r[f"{task}_{met}"]))
                            except (ValueError, KeyError, TypeError):
                                pass
                        return v
                    a, b = vals("post"), vals("pre")
                    if not a or not b:
                        continue
                    d, lo, hi, na, nb = unpaired_delta_ci(a, b)
                    out.append({"model": model, "basis": basis, "task": task,
                                "metric": met, "n_pre": nb, "n_post": na,
                                "pre": float(np.mean(b)), "post": float(np.mean(a)),
                                "post_minus_pre": d, "ci_lo": lo, "ci_hi": hi})
    with open(f"{OUT}/r6f_era_scores_accepted_only.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"[write] {len(out)} rows -> {OUT}/r6f_era_scores_accepted_only.csv", flush=True)

if __name__ == "__main__":
    t0 = time.time()
    r6a()
    recs = build_records()
    json.dump({"n_records": len(recs), "seed": SEED_NEW,
               "n_formulaic": len(FORMULAIC_PHRASES),
               "n_hedging": len(HEDGING_WORDS),
               "n_assertive": len(ASSERTIVE_WORDS)},
              open(f"{OUT}/r6_run_config.json", "w"), indent=2)
    r6b(recs)
    print("=== R6c effect sizes ===", flush=True)
    r6c(recs)
    r6f(recs)
    print(f"[done] {time.time()-t0:.0f}s")
