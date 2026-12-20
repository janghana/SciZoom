import argparse
import json
import os
import signal
import sys
import torch
import torch.multiprocessing as mp
from vllm import LLM, SamplingParams

MINI_BATCH_SIZE = 10
INPUT_FILE = "../scizoom_text_clean.jsonl"
OUTPUT_DIR = "benchmark_results_smart_v4"
MAX_TOKENS = 2048
MAX_RETRIES = 3

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def signal_handler(sig, frame):
    print("\n[!] Interrupted. Cleaning up...")
    sys.exit(0)

TEMPLATE_QWEN1 = """<|im_start|>system
You are a helpful AI assistant for academic summarization.
Your task is to draft a structured abstract from the provided paper text.
Constraints: Return ONLY a valid JSON object.<|im_end|>
<|im_start|>user
[Full Paper Text]
{full_text}

Response (JSON) format:
{
    "abstract": "Drafted abstract text.",
    "contributions": ["Contribution 1", "Contribution 2", "Contribution 3"],
    "tldr": "One sentence summary."
}<|im_end|>
<|im_start|>assistant
"""

TEMPLATE_LLAMA2 = """<s>[INST] <<SYS>>
You are a helpful AI assistant for academic summarization.
Your task is to draft a structured abstract from the provided paper text.
Constraints: Return ONLY a valid JSON object.
<</SYS>>

[Full Paper Text]
{full_text}

Response (JSON) format:
{{
    "abstract": "Drafted abstract text.",
    "contributions": ["Contribution 1", "Contribution 2", "Contribution 3"],
    "tldr": "One sentence summary."
}} [/INST]"""

TEMPLATE_LLAMA = """<|begin_of_text|><|start_header_id|>system<|end_header_id|}

You are a helpful AI assistant for academic summarization.
Your task is to draft a structured abstract from the provided paper text.
Constraints: Return ONLY a valid JSON object.

<|eot_id|><|start_header_id|>user<|end_header_id|>

[Full Paper Text]
{full_text}

Response (JSON) format:
{
    "abstract": "Drafted abstract text.",
    "contributions": ["Contribution 1", "Contribution 2", "Contribution 3"],
    "tldr": "One sentence summary."
}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

TEMPLATE_GEMMA = """<start_of_turn>user
You are a helpful AI assistant for academic summarization.
Your task is to draft a structured abstract from the provided paper text.
Constraints: Return ONLY a valid JSON object.

[Full Paper Text]
{full_text}

Response (JSON) format:
{
    "abstract": "Drafted abstract text.",
    "contributions": ["Contribution 1", "Contribution 2", "Contribution 3"],
    "tldr": "One sentence summary."
}<end_of_turn>
<start_of_turn>model
"""

TEMPLATE_MISTRAL = """<s>[INST] You are a helpful AI assistant.
Draft a structured abstract (JSON) from the text below.

[Full Paper Text]
{full_text}

Response (JSON) format:
{
    "abstract": "Drafted abstract text.",
    "contributions": ["Contribution 1", "Contribution 2", "Contribution 3"],
    "tldr": "One sentence summary."
} [/INST]"""

def get_prompt(model_name: str, text: str) -> str:
    if "gemma" in model_name.lower():
        return TEMPLATE_GEMMA.replace("{full_text}", text)
    elif "mistral" in model_name.lower():
        return TEMPLATE_MISTRAL.replace("{full_text}", text)
    elif "llama-2" in model_name.lower():
        return TEMPLATE_LLAMA2.replace("{full_text}", text)
    elif "qwen-7b" in model_name.lower() and "qwen2" not in model_name.lower():
        return TEMPLATE_QWEN1.replace("{full_text}", text)
    else:
        return TEMPLATE_LLAMA.replace("{full_text}", text)

def smart_truncate(text: str, max_chars: int = 12000) -> str:
    if len(text) <= max_chars:
        return text
    half = int(max_chars * 0.5)
    return text[:half] + "\n\n... [Content omitted] ...\n\n" + text[-half:]

def is_truncated(output) -> bool:
    finish_reason = output.outputs[0].finish_reason
    return finish_reason == "length"

def extract_json(text: str) -> dict | None:
    if not text:
        return None
    try:
        s = text.find('{')
        e = text.rfind('}') + 1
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

def is_valid(data: dict | None) -> bool:
    if not data:
        return False
    keys = ['abstract', 'contributions', 'tldr']
    return (
        all(k in data and data[k] for k in keys)
        and isinstance(data['contributions'], list)
    )

def gpu_worker(
    worker_idx: int,
    model_name: str,
    papers_chunk: list,
    gpu_id: int,
    shared_counter,
    total_papers: int,
    lock
):
    llm = None

    try:
        os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        model_short = model_name.split("/")[-1]
        out_file = os.path.join(OUTPUT_DIR, f"{model_short}_part_{worker_idx}.jsonl")

        processed = {}
        if os.path.exists(out_file):
            with open(out_file, 'r') as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        processed[data['id']] = data.get('status', 'unknown')
                    except:
                        pass

        success_count = sum(1 for s in processed.values() if s == 'success')
        with lock:
            shared_counter.value += success_count

        llm = LLM(
            model=model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.70,
            max_model_len=8192,
            trust_remote_code=True,
            enforce_eager=False,
            enable_chunked_prefill=True,
        )

        queue = [p for p in papers_chunk if processed.get(p['id']) != 'success']
        if not queue:
            print(f"[Worker {worker_idx}] No pending papers. Done.")
            return

        failed_retry = sum(1 for p in queue if p['id'] in processed)
        print(f"[Worker {worker_idx}] Processing {len(queue)} papers on GPU {gpu_id} ({failed_retry} retries)")

        with open(out_file, 'a', encoding='utf-8') as f:
            for i in range(0, len(queue), MINI_BATCH_SIZE):
                batch_docs = queue[i : i + MINI_BATCH_SIZE]
                active_indices = list(range(len(batch_docs)))
                final_results = [None] * len(batch_docs)

                truncation_counts = [0] * len(batch_docs)

                for attempt in range(1, MAX_RETRIES + 1):
                    if not active_indices:
                        break

                    prompts = []
                    for idx in active_indices:
                        doc = batch_docs[idx]
                        full_text = doc.get('full_text', '') or ""

                        base_max = 10000 - (2000 * (attempt - 1))
                        if truncation_counts[idx] > 0:
                            base_max = max(4000, base_max - 2000)

                        input_text = smart_truncate(full_text, base_max)
                        prompts.append(get_prompt(model_name, input_text))

                    current_max_tokens = MAX_TOKENS + (512 * (attempt - 1))

                    current_params = SamplingParams(
                        temperature=0.1 + (0.1 * (attempt - 1)),
                        max_tokens=current_max_tokens,
                        stop=["<|eot_id|>", "<end_of_turn>", "</s>", "```"]
                    )

                    try:
                        outputs = llm.generate(prompts, current_params)
                    except Exception as e:
                        print(f"[Worker {worker_idx}] Generate error (attempt {attempt}): {e}")
                        continue

                    next_indices = []
                    for local_idx, (idx, output) in enumerate(zip(active_indices, outputs)):
                        gen_text = output.outputs[0].text.strip()
                        if gen_text.startswith("```json"):
                            gen_text = gen_text.replace("```json", "").replace("```", "")

                        was_truncated = is_truncated(output)
                        if was_truncated:
                            truncation_counts[idx] += 1

                        parsed = extract_json(gen_text)

                        if is_valid(parsed):
                            final_results[idx] = {
                                "id": batch_docs[idx]['id'],
                                "year": batch_docs[idx].get('year'),
                                "model": model_short,
                                "generated": gen_text,
                                "status": "success",
                                "attempts": attempt,
                                "was_truncated": was_truncated
                            }
                        else:
                            if attempt == MAX_RETRIES:

                                fail_reason = "truncated" if was_truncated else "invalid_json"
                                final_results[idx] = {
                                    "id": batch_docs[idx]['id'],
                                    "year": batch_docs[idx].get('year'),
                                    "model": model_short,
                                    "generated": gen_text,
                                    "status": "failed",
                                    "fail_reason": fail_reason,
                                    "attempts": attempt,
                                    "truncation_count": truncation_counts[idx]
                                }
                            else:
                                next_indices.append(idx)

                    active_indices = next_indices

                for res in final_results:
                    if res:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")

                f.flush()
                os.fsync(f.fileno())

                with lock:
                    shared_counter.value += len(batch_docs)
                    current = shared_counter.value
                    percent = (current / total_papers) * 100
                    print(f"[Progress] {current}/{total_papers} ({percent:.2f}%) - Worker {worker_idx}")

    except Exception as e:
        print(f"[Worker {worker_idx}] Fatal error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        print(f"[Worker {worker_idx}] Cleaning up GPU {gpu_id}...")
        if llm is not None:
            del llm
        torch.cuda.empty_cache()
        print(f"[Worker {worker_idx}] Cleanup done.")

def main():
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    parser = argparse.ArgumentParser(description="Multi-GPU vLLM Benchmark Runner")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model name")
    parser.add_argument("--gpus", type=str, default="0,1,2,3", help="Comma-separated GPU IDs")
    args = parser.parse_args()

    used_gpus = [int(x) for x in args.gpus.split(',')]
    num_gpus = len(used_gpus)

    print(f"[Main] Model: {args.model}")
    print(f"[Main] GPUs: {used_gpus}")

    all_papers = []
    with open(INPUT_FILE, 'r') as f:
        for line in f:
            try:
                all_papers.append(json.loads(line))
            except:
                pass

    total_papers = len(all_papers)
    print(f"[Main] Total papers: {total_papers}")

    chunk_size = len(all_papers) // num_gpus
    chunks = [all_papers[i * chunk_size : (i + 1) * chunk_size] for i in range(num_gpus)]
    if len(all_papers) > num_gpus * chunk_size:
        chunks[-1].extend(all_papers[num_gpus * chunk_size:])

    mp.set_start_method('spawn', force=True)
    shared_counter = mp.Value('i', 0)
    lock = mp.Lock()

    processes = []
    for i in range(num_gpus):
        p = mp.Process(
            target=gpu_worker,
            args=(i, args.model, chunks[i], used_gpus[i], shared_counter, total_papers, lock)
        )
        p.start()
        processes.append(p)
        print(f"[Main] Started worker {i} on GPU {used_gpus[i]}")

    try:
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        print("\n[Main] KeyboardInterrupt received. Terminating workers...")
        for p in processes:
            p.terminate()
        for p in processes:
            p.join(timeout=10)
        print("[Main] All workers terminated.")
        sys.exit(1)

    print(f"[Main] All done! Results saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()

'''

nohup python run_benchmark.py --model meta-llama/Meta-Llama-3-8B-Instruct --gpus 0,1,2,3,4,5,6,7 > run_benchmark_smart_llama3.out 2>&1 &
tail -f run_benchmark_smart_llama3.out

nohup python run_benchmark.py --model google/gemma-1.1-7b-it --gpus 0,1,2,3,4,5,6,7 > run_benchmark_smart_gemma.out 2>&1 &
tail -f run_benchmark_smart_gemma.out

nohup python run_benchmark.py --model mistralai/Mistral-7B-Instruct-v0.3 --gpus 1,3,4,7 > run_benchmark_smart_mistral.out 2>&1 &
tail -f run_benchmark_smart_mistral.out

nohup python run_benchmark.py --model Qwen/Qwen2-7B-Instruct --gpus 0,1,2,3,4,5,6,7 > run_benchmark_smart_qwen.out 2>&1 &
tail -f run_benchmark_smart_qwen.out

---
# Llama-3 → GPU 0,1
nohup python run_benchmark.py --model meta-llama/Meta-Llama-3-8B-Instruct --gpus 0,1 > llama3.out 2>&1 &

# Qwen2 → GPU 2,3
nohup python run_benchmark.py --model Qwen/Qwen2-7B-Instruct --gpus 2,3 > qwen2.out 2>&1 &

# Mistral → GPU 4,5
nohup python run_benchmark.py --model mistralai/Mistral-7B-Instruct-v0.3 --gpus 0,1,2,3,4,5,6,7 > mistral.out 2>&1 &

nohup python run_benchmark.py --model 01-ai/Yi-6B-Chat --gpus 6,7 > yi6b.out 2>&1 &

# Gemma → GPU 6,7
HF_TOKEN=your_hf_token nohup python run_benchmark.py --model google/gemma-1.1-7b-it --gpus 6,7 > gemma.out 2>&1 &

tail -f llama3.out
tail -f qwen2.out
tail -f mistral.out
tail -f gemma.out

cd ${HOME_ROOT}/${WORKSPACE}/SciZoom/scripts_llm

nohup python run_benchmark.py --model meta-llama/Llama-2-7b-chat-hf --gpus 0,1 > llama2.out 2>&1 &
nohup python run_benchmark.py --model mistralai/Mistral-7B-Instruct-v0.1 --gpus 2,3 > mistral01.out 2>&1 &
nohup python run_benchmark.py --model Qwen/Qwen-7B-Chat --gpus 4,5 > qwen1.out 2>&1 &
nohup python run_benchmark.py --model meta-llama/Llama-3.1-8B-Instruct --gpus 6,7 > llama31.out 2>&1 &

tail -f llama2.out

'''
