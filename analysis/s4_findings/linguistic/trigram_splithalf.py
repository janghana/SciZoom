import collections, csv, json, os, random, re, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from common.stats import rate_ratio_ci, mannwhitney_rank_biserial, SEED_NEW

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R6_linguistic/run2"
os.makedirs(OUT, exist_ok=True)
N_SELECT = 100
MIN_FREQ = 5.0
TOPIC_TERMS = ['llm', 'llms', 'language model', 'large language', 'chatgpt', 'gpt',
               'diffusion', 'lora', 'prompt', 'instruction', 'transformer',
               'multimodal', 'vision language']

def is_topic_specific(ngram_str):
    return any(term in ngram_str.lower() for term in TOPIC_TERMS)

def _tok(text):
    from nltk.tokenize import word_tokenize
    words = word_tokenize((text or "").lower())
    return [w for w in words if w.isalpha() and len(w) >= 2]

def _doc_job(args):
    text, = args
    w = _tok(text)
    tri = list(zip(w, w[1:], w[2:]))
    return collections.Counter(set(tri)), collections.Counter(tri)

def count_era(texts, workers=48, chunk=256, tag=""):
    doc_freq = collections.Counter()
    term_freq = collections.Counter()
    t0 = time.time()
    with Pool(workers) as pool:
        for j, (d, t) in enumerate(pool.imap_unordered(
                _doc_job, [(x,) for x in texts], chunksize=chunk)):
            doc_freq.update(d); term_freq.update(t)
            if (j + 1) % 8000 == 0:
                print(f"  [{tag}] {j+1}/{len(texts)} docs, "
                      f"{len(doc_freq):,} distinct trigrams, "
                      f"{time.time()-t0:.0f}s", flush=True)
    print(f"  [{tag}] done {len(texts)} docs, {len(doc_freq):,} distinct trigrams, "
          f"{time.time()-t0:.0f}s", flush=True)
    return doc_freq, term_freq, len(texts)

def passing_table(pre_doc, n_pre, post_doc, n_post):
    rows = []
    for ng in set(pre_doc) | set(post_doc):
        pre_d = pre_doc.get(ng, 0); post_d = post_doc.get(ng, 0)
        pre_f = pre_d / n_pre * 1000 if n_pre else 0
        post_f = post_d / n_post * 1000 if n_post else 0
        if pre_f + post_f < MIN_FREQ:
            continue
        ngs = " ".join(ng)
        rows.append({"ngram": ngs, "pre_docs": pre_d, "post_docs": post_d,
                     "pre_f_per1k": pre_f, "post_f_per1k": post_f,
                     "ratio": post_f / max(pre_f, 0.1),
                     "topic_specific": int(is_topic_specific(ngs))})
    print(f"  [select] {len(rows):,} trigrams pass min_freq={MIN_FREQ}; "
          f"{sum(r['topic_specific'] for r in rows):,} are topic-specific", flush=True)
    rows.sort(key=lambda r: -r["ratio"])
    return rows

def select(table, variant, n_take=N_SELECT):
    rows = table if variant == "unfiltered" else [r for r in table
                                                  if not r["topic_specific"]]
    return rows[:n_take]

def measure(papers, phrases, field):
    out = []
    for p in papers:
        t = (p.get(field) or "").lower()
        wc = len(t.split())
        if wc < 10:
            continue
        c = sum(t.count(ph) for ph in phrases)
        out.append(c / wc * 1000)
    return out

def main():
    from common.corpus import load_corpus
    t0 = time.time()
    corpus = load_corpus(with_text=False)
    for p in corpus:
        p["abstract_l"] = p.get("abstract") or ""
    print(f"[load] {len(corpus)} papers, {time.time()-t0:.0f}s", flush=True)

    rng = random.Random(SEED_NEW)
    by = collections.defaultdict(list)
    for p in corpus:
        by[(p["venue"], p["year"])].append(p)
    half = {}
    for k in sorted(by):
        g = sorted(by[k], key=lambda p: p["id"])
        rng.shuffle(g)
        for i, p in enumerate(g):
            half[p["id"]] = "A" if i % 2 == 0 else "B"
    nA = sum(1 for v in half.values() if v == "A")
    print(f"[split] venue x year interleaved halves, seed {SEED_NEW}: "
          f"A={nA} B={len(half)-nA}", flush=True)

    H = {"A": [p for p in corpus if half[p["id"]] == "A"],
         "B": [p for p in corpus if half[p["id"]] == "B"]}
    published = [r["ngram"] for r in csv.DictReader(
        open(f"{SZ}/SciZoom/post_analysis/trigram_shifts.csv"))]
    print(f"[published] {len(published)} trigrams reloaded", flush=True)

    counts = {}
    for h in ("A", "B"):
        pre = [p["abstract"] or "" for p in H[h] if p["era"] == "pre"]
        post = [p["abstract"] or "" for p in H[h] if p["era"] == "post"]
        print(f"[count] half {h}: pre={len(pre)} post={len(post)}", flush=True)
        pd_, pt_, npre = count_era(pre, tag=f"{h}-pre")
        qd_, qt_, npost = count_era(post, tag=f"{h}-post")
        counts[h] = (pd_, npre, qd_, npost)

    selected = {}
    for h in ("A", "B"):
        pd_, npre, qd_, npost = counts[h]
        tab = passing_table(pd_, npre, qd_, npost)
        with open(f"{OUT}/r6d_passing_trigrams_half_{h}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(tab[0])); w.writeheader()
            w.writerows(tab)
        print(f"[write] {len(tab)} rows -> r6d_passing_trigrams_half_{h}.csv", flush=True)
        for variant in ("unfiltered", "style"):
            sel = select(tab, variant)
            selected[(h, variant)] = [r["ngram"] for r in sel]
            with open(f"{OUT}/r6d_selected_on_half_{h}_{variant}.csv", "w",
                      newline="") as f:
                w = csv.writer(f)
                w.writerow(["rank", "ngram", "ratio_in_selection_half",
                            "pre_docs", "post_docs", "topic_specific"])
                for i, r in enumerate(sel):
                    w.writerow([i + 1, r["ngram"], round(r["ratio"], 3),
                                r["pre_docs"], r["post_docs"], r["topic_specific"]])
            ov = len(set(selected[(h, variant)]) & set(published))
            print(f"[select] half {h} / {variant}: {len(sel)} trigrams, "
                  f"{ov}/{len(published)} overlap the published list", flush=True)

    rows = []
    for field in ("abstract",):
        variants = [("published_whole_corpus", published, "whole_corpus")]
        for h in ("A", "B"):
            for variant in ("unfiltered", "style"):
                variants.append((f"selected_on_{h}_{variant}",
                                 selected[(h, variant)], h))
        for listname, phrases, sel_half in variants:
            for eval_half in ("A", "B"):
                pre = measure([p for p in H[eval_half] if p["era"] == "pre"],
                              phrases, field)
                post = measure([p for p in H[eval_half] if p["era"] == "post"],
                               phrases, field)
                rr, lo, hi, na, nb = rate_ratio_ci(post, pre)
                U, p, rb = mannwhitney_rank_biserial(post, pre)
                rows.append({
                    "field": field, "phrase_list": listname,
                    "selection_half": sel_half, "evaluation_half": eval_half,
                    "in_sample": sel_half == eval_half or sel_half == "whole_corpus",
                    "n_phrases": len(phrases), "n_pre": nb, "n_post": na,
                    "pre_per1k": float(np.mean(pre)), "post_per1k": float(np.mean(post)),
                    "rate_ratio": rr, "rr_lo": lo, "rr_hi": hi,
                    "mannwhitney_U": U, "p": p, "rank_biserial_r": rb})
                print(f"  [{field:<10}] {listname:<22}eval={eval_half} "
                      f"in_sample={rows[-1]['in_sample']!s:<5} "
                      f"RR={rr:.3f} [{lo:.3f}, {hi:.3f}] r_rb={rb:+.4f}", flush=True)
    with open(f"{OUT}/r6d_splithalf_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ov = {f"overlap_{h}_{v}_published":
          len(set(selected[(h, v)]) & set(published))
          for h in ("A", "B") for v in ("unfiltered", "style")}
    ov.update({f"overlap_A_B_{v}":
               len(set(selected[("A", v)]) & set(selected[("B", v)]))
               for v in ("unfiltered", "style")})
    json.dump({"seed": SEED_NEW, "n_select": N_SELECT, "min_freq": MIN_FREQ,
               "topic_terms": TOPIC_TERMS, "n_half_A": nA, "n_half_B": len(half) - nA,
               "published_list_topic_specific": sum(
                   1 for g in published if is_topic_specific(g)),
               **ov},
              open(f"{OUT}/r6d_run_config.json", "w"), indent=2)
    print(f"[done] {time.time()-t0:.0f}s -> {OUT}/r6d_splithalf_results.csv")

if __name__ == "__main__":
    main()
