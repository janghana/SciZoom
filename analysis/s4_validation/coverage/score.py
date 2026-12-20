import argparse, collections, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SZ = os.environ.get("SCIZOOM_ROOT", ".")
OUT = f"{SZ}/ACL_rebuttal_Oct/R5_coverage"
PAIRINGS = ("coverage", "reverse", "input_support")

def load_gen(paths):
    recs = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    return recs

def build_pairs(recs):
    jobs = []
    for r in recs:
        au = [str(x).strip() for x in r["author_contributions"] if str(x).strip()]
        ge = [str(x).strip() for x in r["gen_contributions"] if str(x).strip()]
        au_doc = " ".join(au)
        ge_doc = " ".join(ge)
        for i, c in enumerate(au):
            if ge_doc:
                jobs.append(("coverage", r["id"], i, c, ge_doc))
        for i, c in enumerate(ge):
            if au_doc:
                jobs.append(("reverse", r["id"], i, c, au_doc))
            jobs.append(("input_support", r["id"], i, c, r["generator_input"]))
    return jobs

def run_minicheck(jobs, out_path, batch, model):
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for r in csv.DictReader(f):
                done.add((r["pairing"], r["id"], r["item_idx"]))
        print(f"[resume] {len(done)} already scored", flush=True)
    todo = [j for j in jobs if (j[0], j[1], str(j[2])) not in done]
    todo.sort(key=lambda j: (j[0], j[1], j[2]))
    print(f"[minicheck] {len(todo)} of {len(jobs)} claims to score", flush=True)
    if not todo:
        return
    from common import minicheck_shim as mc_shim; mc_shim.install()
    from minicheck.minicheck import MiniCheck
    scorer = MiniCheck(model_name=model, enable_prefix_caching=True, cache_dir=None)
    print("[minicheck] loaded", flush=True)
    write_header = not os.path.exists(out_path)
    t0 = time.time()
    with open(out_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["pairing", "id", "item_idx", "pred_label", "support_prob"])
        for i in range(0, len(todo), batch):
            b = todo[i:i + batch]
            labels, probs, _, _ = scorer.score(docs=[x[4] for x in b],
                                               claims=[x[3] for x in b])
            for x, lab, pr in zip(b, labels, probs):
                w.writerow([x[0], x[1], x[2], lab, pr])
            f.flush(); os.fsync(f.fileno())
            seen = i + len(b)
            el = time.time() - t0
            if i == 0:
                print(f"[example] pairing={b[0][0]} claim={b[0][3][:110]!r} "
                      f"label={labels[0]} prob={probs[0]:.3f}", flush=True)
            print(f"[progress] {seen}/{len(todo)} {el:.0f}s "
                  f"{seen/max(el,1e-9):.1f} claim/s "
                  f"ETA {(len(todo)-seen)/max(seen/max(el,1e-9),1e-9)/60:.1f} min",
                  flush=True)
    print(f"[minicheck] done {time.time()-t0:.0f}s -> {out_path}", flush=True)

def run_nli(jobs, out_path, batch):
    sel = [j for j in jobs if j[0] == "coverage"]
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for r in csv.DictReader(f):
                done.add((r["id"], r["item_idx"]))
        print(f"[resume-nli] {len(done)} already scored", flush=True)
    todo = [j for j in sel if (j[1], str(j[2])) not in done]
    print(f"[nli] {len(todo)} of {len(sel)} coverage claims to score", flush=True)
    if not todo:
        return
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    name = "microsoft/deberta-large-mnli"
    tok = AutoTokenizer.from_pretrained(name)

    model = AutoModelForSequenceClassification.from_pretrained(
        name, dtype=torch.float32).eval().cuda()
    id2label = model.config.id2label
    print(f"[nli] {name} labels={id2label}", flush=True)
    write_header = not os.path.exists(out_path)
    t0 = time.time()
    with open(out_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["id", "item_idx", "label", "p_entail", "p_neutral",
                        "p_contradict"])
        for i in range(0, len(todo), batch):
            b = todo[i:i + batch]
            enc = tok([x[4] for x in b], [x[3] for x in b], truncation=True,
                      max_length=512, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = model(**enc).logits.float()
            pr = torch.softmax(logits, dim=-1).cpu().numpy()
            for x, row in zip(b, pr):
                d = {id2label[k].upper(): float(row[k]) for k in range(len(row))}
                lab = id2label[int(row.argmax())].upper()
                w.writerow([x[1], x[2], lab, d.get("ENTAILMENT", ""),
                            d.get("NEUTRAL", ""), d.get("CONTRADICTION", "")])
            f.flush()
            seen = i + len(b)
            if (i // batch) % 20 == 0:
                el = time.time() - t0
                print(f"[nli progress] {seen}/{len(todo)} {el:.0f}s "
                      f"{seen/max(el,1e-9):.1f} claim/s", flush=True)
    print(f"[nli] done {time.time()-t0:.0f}s -> {out_path}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--nli-batch", type=int, default=64)
    ap.add_argument("--model", default="Bespoke-MiniCheck-7B")
    ap.add_argument("--skip-nli", action="store_true")
    ap.add_argument("--nli-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(f"{OUT}/scores", exist_ok=True)
    recs = load_gen(a.gen)
    print(f"[load] {len(recs)} papers", flush=True)
    jobs = build_pairs(recs)
    c = collections.Counter(j[0] for j in jobs)
    print(f"[pairs] {dict(c)}", flush=True)
    if not a.nli_only:
        run_minicheck(jobs, f"{OUT}/scores/minicheck_{a.tag}.csv", a.batch, a.model)
    if not a.skip_nli:
        run_nli(jobs, f"{OUT}/scores/nli_coverage_{a.tag}.csv", a.nli_batch)
    print("[done]")

if __name__ == "__main__":
    main()
