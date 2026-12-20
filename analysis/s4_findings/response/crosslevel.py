import argparse, collections, csv, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.stats import clopper_pearson

PAIRS = [("abs->tldr", "gen_abstract", "gen_tldr"),
         ("abs->contrib", "gen_abstract", "gen_contrib"),
         ("contrib->tldr", "gen_contrib", "gen_tldr")]
NAME = "microsoft/deberta-large-mnli"

def parse(rec):
    if "gen_abstract" in rec:
        return rec
    g = rec.get("generated") or ""
    try:
        s = g.find("{"); e = g.rfind("}") + 1
        d = json.loads(g[s:e]) if s != -1 and e > 0 else {}
    except Exception:
        d = {}
    c = d.get("contributions") or ""
    if isinstance(c, list):
        c = " ".join(str(x) for x in c)
    out = dict(rec)
    out["gen_abstract"] = d.get("abstract") or ""
    out["gen_contrib"] = c
    out["gen_tldr"] = d.get("tldr") or ""
    return out

def truncate_pair(premise, hypothesis, tok, max_len=1024):
    p = tok.encode(premise, add_special_tokens=False)
    h = tok.encode(hypothesis, add_special_tokens=False)
    budget = max_len - 3
    if len(p) + len(h) > budget:
        pb = min(len(p), int(budget * 2 / 3))
        hb = budget - pb
        h = h[:hb]; p = p[:pb]
        premise = tok.decode(p, skip_special_tokens=True)
        hypothesis = tok.decode(h, skip_special_tokens=True)
    return premise, hypothesis

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases-out", default="")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        NAME, dtype=torch.float32).eval().cuda()
    id2label = {k: v.upper() for k, v in model.config.id2label.items()}
    print(f"[setup] {NAME} labels={id2label}", flush=True)

    rows, cases = [], []
    for path in a.gen:
        for p in sorted(glob.glob(path)):
            tag = os.path.basename(p).replace(".jsonl", "")
            recs = []
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        recs.append(parse(json.loads(line)))
            t0 = time.time()
            for pair, pk, hk in PAIRS:
                items = [(r.get("id", ""), *truncate_pair(r[pk], r[hk], tok))
                         for r in recs if r.get(pk) and r.get(hk)]
                cnt = collections.Counter()
                for i in range(0, len(items), a.batch):
                    b = items[i:i + a.batch]
                    enc = tok([x[1] for x in b], [x[2] for x in b], truncation=True,
                              max_length=1024, padding=True,
                              return_tensors="pt").to("cuda")
                    with torch.no_grad():
                        lg = model(**enc).logits
                    for x, k in zip(b, lg.argmax(-1).tolist()):
                        lab = id2label[k]
                        cnt[lab] += 1
                        if lab == "CONTRADICTION" and a.cases_out:
                            cases.append({"file": tag, "pair": pair, "id": x[0],
                                          "premise": x[1][:600],
                                          "hypothesis": x[2][:600]})
                tot = sum(cnt.values())
                if not tot:
                    continue
                row = {"file": tag, "pair": pair, "n": tot}
                for lab in ("ENTAILMENT", "NEUTRAL", "CONTRADICTION"):
                    m, lo, hi = clopper_pearson(cnt[lab], tot)
                    row[lab.lower()] = m
                    row[f"{lab.lower()}_lo"] = lo
                    row[f"{lab.lower()}_hi"] = hi
                rows.append(row)
                print(f"  {tag:<28}{pair:<16}n={tot:<6}"
                      f"E={row['entailment']*100:6.2f}%  "
                      f"C={row['contradiction']*100:5.2f}%  "
                      f"{time.time()-t0:.0f}s", flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[write] {len(rows)} rows -> {a.out}", flush=True)
    if a.cases_out and cases:
        import random
        random.Random(20261125).shuffle(cases)
        with open(a.cases_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader()
            w.writerows(cases)
        print(f"[write] {len(cases)} contradiction cases -> {a.cases_out} "
              f"(seed-20261125 random order)", flush=True)

if __name__ == "__main__":
    main()
