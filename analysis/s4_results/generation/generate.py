import argparse, json, os, sys, time

MAX_TOKENS = 2048
MAX_RETRIES = 3
OMIT = "\n\n... [Content omitted] ...\n\n"

SYSTEM_TEXT = ("You are a helpful AI assistant for academic summarization.\n"
               "Your task is to draft a structured abstract from the provided paper text.\n"
               "Constraints: Return ONLY a valid JSON object.")
SYSTEM_TEXT_MISTRAL = ("You are a helpful AI assistant.\n"
                       "Draft a structured abstract (JSON) from the text below.")
USER_TEMPLATE = """[Full Paper Text]
{full_text}

Response (JSON) format:
{
    "abstract": "Drafted abstract text.",
    "contributions": ["Contribution 1", "Contribution 2", "Contribution 3"],
    "tldr": "One sentence summary."
}"""

TEMPLATE_QWEN1 = """<|im_start|>system
""" + SYSTEM_TEXT + """<|im_end|>
<|im_start|>user
""" + USER_TEMPLATE + """<|im_end|>
<|im_start|>assistant
"""

TEMPLATE_LLAMA = """<|begin_of_text|><|start_header_id|>system<|end_header_id|}

""" + SYSTEM_TEXT + """

<|eot_id|><|start_header_id|>user<|end_header_id|>

""" + USER_TEMPLATE + """<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

TEMPLATE_MISTRAL = """<s>[INST] """ + SYSTEM_TEXT_MISTRAL + """

""" + USER_TEMPLATE + """ [/INST]"""

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "abstract": {"type": "string"},
        "contributions": {"type": "array", "items": {"type": "string"},
                          "minItems": 1},
        "tldr": {"type": "string"},
    },
    "required": ["abstract", "contributions", "tldr"],
    "additionalProperties": False,
}

def extract_json(text):
    if not text:
        return None
    try:
        s = text.find('{'); e = text.rfind('}') + 1
        if s == -1:
            return None
        if e == 0:
            partial = text[s:]
            if '"contributions"' in partial and partial.count('[') > partial.count(']'):
                partial = partial.rstrip().rstrip(',') + '"],"tldr":"(truncated)"}'
            else:
                partial = partial.rstrip().rstrip(',') + '}'
            try:
                return json.loads(partial)
            except json.JSONDecodeError:
                return None
        return json.loads(text[s:e])
    except json.JSONDecodeError:
        return None

def is_valid(data):
    if not data:
        return False
    keys = ['abstract', 'contributions', 'tldr']
    return all(k in data and data[k] for k in keys) and isinstance(data['contributions'], list)

def published_prompt(model_name, text):
    ml = model_name.lower()
    if "mistral" in ml:
        tpl = TEMPLATE_MISTRAL
    elif "qwen-7b" in ml and "qwen2" not in ml:
        tpl = TEMPLATE_QWEN1
    else:
        tpl = TEMPLATE_LLAMA
    return tpl.replace("{full_text}", text)

class PromptBuilder:
    def __init__(self, model_name, mode, tok, template_kwargs=None):
        self.model = model_name
        self.mode = mode
        self.tok = tok
        self.template_kwargs = template_kwargs or {}
        self.note = ""
        ml = model_name.lower()
        self.sys_text = SYSTEM_TEXT_MISTRAL if "mistral" in ml else SYSTEM_TEXT
        self.has_tpl = getattr(tok, "chat_template", None) is not None if tok else False
        if mode == "chat" and not self.has_tpl:
            self.note = ("no chat_template in the tokenizer; the model repo's official "
                         "ChatML format is used, which is the published template")
        elif mode == "chat":
            self.note = ("tokenizer.apply_chat_template, system + user roles"
                         + (f", template kwargs {self.template_kwargs}"
                            if self.template_kwargs else ""))

    def build(self, text):
        user = USER_TEMPLATE.replace("{full_text}", text)
        if self.mode == "published" or (self.mode == "chat" and not self.has_tpl):
            return published_prompt(self.model, text)
        msgs = [{"role": "system", "content": self.sys_text},
                {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True,
                                            **self.template_kwargs)

def build_input(paper, mode, budget_chars, tok=None, led_tok=None,
                led_budget=16382, body_field="full_text", max_prompt_tokens=0):
    t = paper.get(body_field) or paper.get("full_text") or ""
    if mode == "abstract_only":
        return paper.get("abstract") or "", False
    if mode == "front_back_chars":
        if len(t) <= budget_chars:
            return t, False
        half = budget_chars // 2
        return t[:half] + OMIT + t[-half:], True
    if mode == "led_text":
        ids = led_tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) <= led_budget:
            return t, False
        half = led_budget // 2
        return (led_tok.decode(ids[:half]) + OMIT
                + led_tok.decode(ids[-(led_budget - half):])), True
    if mode in ("body", "body_masked"):
        if not max_prompt_tokens:
            return t, False
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) <= max_prompt_tokens:
            return t, False
        return tok.decode(ids[:max_prompt_tokens]), True
    raise ValueError(mode)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--prompt-mode", default="chat", choices=["published", "chat"])
    ap.add_argument("--json-schema", action="store_true")
    ap.add_argument("--input-mode", default="front_back_chars",
                    choices=["front_back_chars", "led_text", "abstract_only",
                             "body", "body_masked"])
    ap.add_argument("--budget-chars", type=int, default=10000)
    ap.add_argument("--led-model", default="allenai/led-base-16384")
    ap.add_argument("--led-budget", type=int, default=16382)
    ap.add_argument("--body-jsonl", default="",
                    help="jsonl with {id, body} to use instead of full_text")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--reserve-output-tokens", type=int, default=2048)
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--gpu-mem-util", type=float, default=0.45)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--skip-if-too-long", action="store_true",
                    help="R4c: drop papers whose prompt exceeds the native window "
                         "instead of truncating; the count is logged")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from common.corpus import load_corpus
    from transformers import AutoTokenizer

    want = set(l.strip() for l in open(args.ids_file) if l.strip())
    papers = [p for p in load_corpus(with_text=True) if p["id"] in want]
    papers.sort(key=lambda p: p["id"])
    if args.limit:
        papers = papers[: args.limit]
    print(f"[setup] model={args.model} condition={args.condition} "
          f"prompt_mode={args.prompt_mode} json_schema={args.json_schema} "
          f"input_mode={args.input_mode} max_model_len={args.max_model_len}", flush=True)
    print(f"[setup] papers={len(papers)}", flush=True)

    body = {}
    if args.body_jsonl:
        with open(args.body_jsonl) as f:
            for line in f:
                d = json.loads(line)
                body[d["id"]] = d.get("body") or d.get("text") or ""
        print(f"[setup] body text for {len(body)} papers from {args.body_jsonl}",
              flush=True)
        for p in papers:
            if p["id"] in body:
                p["body"] = body[p["id"]]

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
        print(f"[resume] {len(done)} already written", flush=True)
    queue = [p for p in papers if p["id"] not in done]
    if not queue:
        print("[done] nothing to do")
        return

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    led_tok = None
    if args.input_mode == "led_text":
        led_tok = AutoTokenizer.from_pretrained(args.led_model)
        print("[setup] LED tokenizer loaded for the led_text input", flush=True)
    tkw = {}
    if args.no_thinking and getattr(tok, "chat_template", None) \
            and "enable_thinking" in tok.chat_template:
        tkw["enable_thinking"] = False
    pb = PromptBuilder(args.model, args.prompt_mode, tok, tkw)
    print(f"[setup] prompt note: {pb.note or 'published string template'}", flush=True)

    max_prompt = max(0, args.max_model_len - args.reserve_output_tokens)
    tprep = time.time()
    inputs, n_trunc = {}, 0
    for j, p in enumerate(queue):
        bf = "body" if (args.body_jsonl and "body" in p) else "full_text"
        s, cut = build_input(p, args.input_mode, args.budget_chars, tok, led_tok,
                             args.led_budget, bf, max_prompt)
        inputs[p["id"]] = s
        n_trunc += cut
        if (j + 1) % 1000 == 0:
            print(f"[prep] {j+1}/{len(queue)} ({time.time()-tprep:.0f}s)", flush=True)
    print(f"[stats] {n_trunc}/{len(queue)} inputs truncated "
          f"({n_trunc/len(queue)*100:.1f}%)", flush=True)

    n_too_long = 0
    if args.skip_if_too_long or args.input_mode in ("led_text", "body", "body_masked"):
        keep = []
        for p in queue:
            ln = len(tok(pb.build(inputs[p["id"]]), add_special_tokens=False)["input_ids"])
            if ln + args.reserve_output_tokens <= args.max_model_len:
                keep.append(p)
            else:
                n_too_long += 1
        print(f"[stats] {n_too_long}/{len(queue)} prompts exceed "
              f"max_model_len-{args.reserve_output_tokens}", flush=True)
        if args.skip_if_too_long:
            queue = keep
            print(f"[stats] {len(queue)} papers kept", flush=True)
            if not queue:
                print("[done] no paper fits this model's native window")
                json.dump({"n_too_long": n_too_long, "n_kept": 0},
                          open(args.out + ".stats.json", "w"))
                return

    for j, p in enumerate(queue[:3]):
        print(f"[example input {j+1}] id={p['id']} chars={len(inputs[p['id']])} "
              f"{inputs[p['id']][:200]!r}", flush=True)
    print(f"[example prompt] {pb.build(inputs[queue[0]['id']])[:600]!r}", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel_size,
              gpu_memory_utilization=args.gpu_mem_util,
              max_model_len=args.max_model_len, trust_remote_code=True,
              enforce_eager=False, enable_chunked_prefill=True)

    so = None
    if args.json_schema:
        from vllm.sampling_params import StructuredOutputsParams
        so = StructuredOutputsParams(json=JSON_SCHEMA)
        print("[setup] vLLM structured outputs active", flush=True)

    t0 = time.time()
    n_ok = n_fail = 0
    shown = 0
    with open(args.out, "a", encoding="utf-8") as fout:
        for i in range(0, len(queue), args.batch):
            batch = queue[i: i + args.batch]
            active = list(range(len(batch)))
            results = [None] * len(batch)
            for attempt in range(1, MAX_RETRIES + 1):
                if not active:
                    break
                prompts = [pb.build(inputs[batch[idx]["id"]]) for idx in active]
                kw = dict(temperature=0.1 + 0.1 * (attempt - 1),
                          max_tokens=MAX_TOKENS + 512 * (attempt - 1),
                          stop=["<|eot_id|>", "<end_of_turn>", "</s>", "```"])
                if so is not None:
                    kw["structured_outputs"] = so
                    kw.pop("stop")
                params = SamplingParams(**kw)
                outs = llm.generate(prompts, params)
                nxt = []
                for idx, out in zip(active, outs):
                    g = out.outputs[0].text.strip()
                    if g.startswith("```json"):
                        g = g.replace("```json", "").replace("```", "")
                    parsed = extract_json(g)
                    base = {"id": batch[idx]["id"], "year": batch[idx]["year"],
                            "venue": batch[idx]["venue"], "era": batch[idx]["era"],
                            "condition": args.condition,
                            "model": args.model.split("/")[-1],
                            "generated": g, "attempts": attempt,
                            "input_chars": len(inputs[batch[idx]["id"]]),
                            "full_text_chars": len(batch[idx].get("full_text") or "")}
                    if is_valid(parsed):
                        results[idx] = dict(base, status="success")
                    elif attempt == MAX_RETRIES:
                        results[idx] = dict(base, status="failed")
                    else:
                        nxt.append(idx)
                active = nxt
            for r in results:
                if r:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n_ok += r["status"] == "success"
                    n_fail += r["status"] == "failed"
                    if shown < 2 and r["status"] == "success":
                        shown += 1
                        print(f"[example {shown}] id={r['id']} {r['generated'][:400]}",
                              flush=True)
            fout.flush(); os.fsync(fout.fileno())
            el = time.time() - t0
            seen = i + len(batch)
            print(f"[progress] {seen}/{len(queue)} ok={n_ok} fail={n_fail} "
                  f"{el:.0f}s  {seen/max(el,1e-9):.2f} paper/s  "
                  f"ETA {(len(queue)-seen)/max(seen/max(el,1e-9),1e-9)/60:.1f} min",
                  flush=True)
    json.dump({"n_too_long": n_too_long, "n_kept": len(queue),
               "n_ok": n_ok, "n_fail": n_fail, "prompt_note": pb.note,
               "args": vars(args)}, open(args.out + ".stats.json", "w"), indent=2)
    print(f"[done] {n_ok} ok, {n_fail} failed, {time.time()-t0:.0f}s -> {args.out}")

if __name__ == "__main__":
    main()
