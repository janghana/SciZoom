import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SZ = os.environ.get("SCIZOOM_ROOT", ".")
W = f"{SZ}/ACL_rebuttal_Oct"

def main():
    src = f"{W}/R10_strong_model/gen/iv_body_masked.jsonl"
    dst = f"{W}/R10_strong_model/gen_r5format/iv_body_masked.jsonl"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    from common.corpus import load_corpus, load_split
    corpus = {p["id"]: p for p in load_corpus(with_text=False)}
    split = load_split()
    masked = {}
    with open(f"{W}/R10_strong_model/inputs/body_masked_test_author.jsonl") as f:
        for line in f:
            d = json.loads(line)
            masked[d["id"]] = d
    n = 0
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            g = r.get("generated") or ""
            try:
                s = g.find("{"); e = g.rfind("}") + 1
                d = json.loads(g[s:e]) if s != -1 and e > 0 else {}
            except Exception:
                d = {}
            gen = d.get("contributions") or []
            if isinstance(gen, str):
                gen = [gen]
            p = corpus.get(r["id"], {})
            m = masked.get(r["id"], {})
            fo.write(json.dumps({
                "id": r["id"], "venue": r.get("venue"), "year": r.get("year"),
                "era": r.get("era"), "split": split.get(r["id"]),
                "author_contributions": [str(x) for x in (p.get("contributions") or [])],
                "gen_contributions": [str(x) for x in gen],
                "stage3_response": g,
                "generator_input": "(R10 condition iv: the masked paper body)",
                "n_spans_masked": m.get("n_spans_masked", ""),
                "mask_status": m.get("mask_status", ""),
                "intro_found": "", "intro_found_original": "",
                "whitespace_collapsed": "",
                "leak_items": m.get("leak_items", 0),
                "leak_any": m.get("leak_any", False),
                "leak_all": False,
                "n_author_items": len(p.get("contributions") or []),
                "input_tokens": "", "mask_mode": "r10_body_masked",
            }, ensure_ascii=False) + "\n")
            n += 1
    print(f"[write] {n} records -> {dst}")

if __name__ == "__main__":
    main()
