import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from coverage_generate import mask_contrib_span, norm

SZ = os.environ.get("SCIZOOM_ROOT", ".")
V1 = f"{SZ}/NAACL2026/v1"
OUT = f"{SZ}/ACL_rebuttal_Oct/R10_strong_model/inputs"
os.makedirs(OUT, exist_ok=True)

def main():
    from common.corpus import load_corpus, load_split
    spans = json.load(open(f"{V1}/02_human_eval/stage1_spans.json"))
    corpus = load_corpus(with_text=True)
    split = load_split()
    test = [p for p in corpus if split.get(p["id"]) == "test"]
    test.sort(key=lambda p: p["id"])
    print(f"[data] test papers: {len(test)}", flush=True)

    with open(f"{OUT}/body_test.jsonl", "w") as f:
        for p in test:
            f.write(json.dumps({"id": p["id"], "body": p.get("full_text") or ""},
                               ensure_ascii=False) + "\n")
    print(f"[write] body_test.jsonl ({len(test)} papers)", flush=True)

    aut = [p for p in test if p.get("contrib_source") == "rule_validated"]
    stats = collections.Counter()
    leak_any = 0
    with open(f"{OUT}/body_masked_test_author.jsonl", "w") as f:
        for p in aut:
            ft = p.get("full_text") or ""
            masked, n, status = mask_contrib_span(ft, p["id"], spans)
            stats[status] += 1
            t = norm(masked)
            items = [str(x) for x in (p.get("contributions") or []) if str(x).strip()]
            hits = [norm(x) in t for x in items]
            leak_any += any(hits)
            f.write(json.dumps({"id": p["id"], "body": masked,
                                "n_spans_masked": n, "mask_status": status,
                                "leak_any": bool(any(hits)),
                                "leak_items": int(sum(hits)),
                                "n_items": len(items)}, ensure_ascii=False) + "\n")
    with open(f"{OUT}/ids_test_author.txt", "w") as f:
        for p in aut:
            f.write(p["id"] + "\n")
    print(f"[write] body_masked_test_author.jsonl ({len(aut)} papers), "
          f"mask {dict(stats)}, leak_any {leak_any}/{len(aut)} "
          f"= {leak_any/len(aut)*100:.2f}%", flush=True)

if __name__ == "__main__":
    main()
