import json, os, random, collections

ROOT = os.environ.get("SCIZOOM_ROOT", ".")
SRC = f"{ROOT}/SciZoom/scizoom_text_clean.jsonl"
ICLR2023_CONTRIB = f"{ROOT}/SciZoom/pre_analysis/iclr_2023_contributions.jsonl"
GEN_DIR = f"{ROOT}/SciZoom/scripts_llm/final_outputs"
V1 = f"{ROOT}/NAACL2026/v1"

SEED = 20261009
MODELS = [
    "Mistral-7B-Instruct-v0.1", "Mistral-7B-Instruct-v0.3",
    "Meta-Llama-3-8B-Instruct", "Llama-3.1-8B-Instruct",
    "Qwen-7B-Chat", "Qwen2-7B-Instruct",
]
ERA_VENUES = ["NeurIPS", "ICLR"]
N_BOOT, CI = 1000, 0.95

def is_pre(venue, year):
    return (venue == "ICLR" and 2020 <= year <= 2023) or \
           (venue == "NeurIPS" and 2021 <= year <= 2022)

def _iclr2023_source_map():
    m = {}
    with open(ICLR2023_CONTRIB) as f:
        for line in f:
            d = json.loads(line)
            m[d["id"]] = d["contrib_source"]
    return m

def load_corpus(with_text=True, verbose=True):
    fix = _iclr2023_source_map()
    out, n_fixed = [], 0
    with open(SRC) as f:
        for line in f:
            d = json.loads(line)
            if d.get("contrib_source") is None and d["id"] in fix:
                d["contrib_source"] = fix[d["id"]]
                d["_source_repaired"] = True
                n_fixed += 1
            d["era"] = "pre" if is_pre(d["venue"], d["year"]) else "post"
            if not with_text:
                d.pop("full_text", None)
            out.append(d)
    if verbose:
        print(f"[load_corpus] {len(out)} papers, contrib_source repaired for {n_fixed}")
        c = collections.Counter(d["contrib_source"] for d in out)
        print(f"[load_corpus] contrib_source: {dict(c)}")
    return out

def load_split():
    s = {}
    for name in ("train", "val", "test"):
        with open(f"{V1}/01_split/{name}_ids.txt") as f:
            for line in f:
                s[line.strip()] = name
    return s
