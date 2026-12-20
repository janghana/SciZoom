import csv, json, os, random, sys, collections, time
sys.path.insert(0, os.path.dirname(__file__))
from common.corpus import load_corpus, SEED, V1

t0 = time.time()
OUT = f"{V1}/01_split"
os.makedirs(OUT, exist_ok=True)
papers = load_corpus(with_text=False)

strata = collections.defaultdict(list)
for p in papers:
    strata[(p["venue"], p["year"])].append(p["id"])

rng = random.Random(SEED)
assign = {}
for key in sorted(strata):
    ids = sorted(strata[key])
    rng.shuffle(ids)
    n = len(ids)
    n_val = round(n * 0.1)
    n_test = round(n * 0.1)
    n_train = n - n_val - n_test
    for i, pid in enumerate(ids):
        assign[pid] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    print(f"[stratum] {key[0]:8s} {key[1]}  n={n:5d} -> train {n_train:5d} val {n_val:4d} test {n_test:4d}")

for name in ("train", "val", "test"):
    sel = sorted(pid for pid, s in assign.items() if s == name)
    with open(f"{OUT}/{name}_ids.txt", "w") as f:
        f.write("\n".join(sel) + "\n")
    print(f"[write] {name}: {len(sel)} ids")

rows = collections.defaultdict(lambda: {"n": 0, "tldr": 0, "author_written": 0, "llm_generated": 0})
for p in papers:
    k = (p["venue"], p["year"], p["era"], assign[p["id"]])
    r = rows[k]
    r["n"] += 1
    if p.get("tldr"):
        r["tldr"] += 1
    if p.get("contrib_source") == "rule_validated":
        r["author_written"] += 1
    elif p.get("contrib_source") == "llm_generated":
        r["llm_generated"] += 1

with open(f"{OUT}/split_stats.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["venue", "year", "era", "split", "n", "n_tldr", "n_author_written", "n_llm_generated"])
    for k in sorted(rows):
        r = rows[k]
        w.writerow([*k, r["n"], r["tldr"], r["author_written"], r["llm_generated"]])

tot = collections.Counter()
for k, r in rows.items():
    tot[k[3]] += r["n"]
print(f"[total] {dict(tot)}  sum={sum(tot.values())}")
for name in ("train", "val", "test"):
    sub = {k: v for k, v in rows.items() if k[3] == name}
    print(f"[{name}] tldr={sum(v['tldr'] for v in sub.values())} "
          f"author={sum(v['author_written'] for v in sub.values())} "
          f"llm={sum(v['llm_generated'] for v in sub.values())}")
json.dump({"seed": SEED, "ratio": {"train": 0.8, "val": 0.1, "test": 0.1},
           "stratify_by": ["venue", "year"], "n_papers": len(papers)},
          open(f"{OUT}/run_config.json", "w"), indent=2)
print(f"[done] {time.time()-t0:.1f}s")
