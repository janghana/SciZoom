import json

MAX_TOKENS = 2048
MAX_RETRIES = 3
BASE_CHARS = 10000
OMIT = "\n\n... [Content omitted] ...\n\n"
STOPS = ["<|eot_id|>", "<end_of_turn>", "</s>", "```"]

PROMPT_CORE = """[Full Paper Text]
{full_text}

Response (JSON) format:
{
    "abstract": "Drafted abstract text.",
    "contributions": ["Contribution 1", "Contribution 2", "Contribution 3"],
    "tldr": "One sentence summary."
}"""

SYSTEM = ("You are a helpful AI assistant for academic summarization.\n"
          "Your task is to draft a structured abstract from the provided paper text.\n"
          "Constraints: Return ONLY a valid JSON object.")

def smart_truncate(text, max_chars=BASE_CHARS):
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + OMIT + text[-half:]

def budget_for_attempt(attempt, hit_token_cap_before=False):
    b = BASE_CHARS - 2000 * (attempt - 1)
    if hit_token_cap_before:
        b = max(4000, b - 2000)
    return b

def sampling_for_attempt(attempt):
    return {"temperature": 0.1 + 0.1 * (attempt - 1),
            "max_tokens": MAX_TOKENS + 512 * (attempt - 1),
            "stop": STOPS}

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

def run(full_text, model_id, use_chat_template=True):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    llm = LLM(model=model_id, max_model_len=8192, gpu_memory_utilization=0.70,
              tensor_parallel_size=1, enable_chunked_prefill=True,
              trust_remote_code=True)
    hit_cap = False
    for attempt in range(1, MAX_RETRIES + 1):
        text = smart_truncate(full_text, budget_for_attempt(attempt, hit_cap))
        user = PROMPT_CORE.replace("{full_text}", text)
        if use_chat_template and getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True)
        else:
            raise SystemExit("see benchmark/run_benchmark.py for the published string "
                             "templates, reproduced verbatim there")
        sp = sampling_for_attempt(attempt)
        out = llm.generate([prompt], SamplingParams(**sp))[0].outputs[0]
        gen = out.text.strip()
        hit_cap = out.finish_reason == "length"
        data = extract_json(gen)
        if is_valid(data):
            return {"status": "success", "attempts": attempt, "data": data}
    return {"status": "failed", "attempts": MAX_RETRIES, "raw": gen}
