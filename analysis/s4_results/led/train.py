import argparse, csv, json, os, random, sys, time, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

MODEL = "allenai/led-base-16384"
MAX_INPUT = 16384
GEN_MAX = {"abs": 512, "contrib": 512, "tldr": 64}
REF_FIELD = {"abs": "abstract", "contrib": "contributions", "tldr": "tldr"}

OMIT = "\n\n... [Content omitted] ...\n\n"

def smart_truncate_chars(text, max_chars):
    if len(text) <= max_chars:
        return text, False
    half = max_chars // 2
    return text[:half] + OMIT + text[-half:], True

def front_back(text, tok, budget):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= budget:
        return text, False
    half = budget // 2
    return (tok.decode(ids[:half]) + "\n\n... [Content omitted] ...\n\n"
            + tok.decode(ids[-(budget - half):])), True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["abs", "contrib", "tldr"])
    ap.add_argument("--train-era", required=True, choices=["pre", "post", "mixed"])
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-bs", type=int, default=4)
    ap.add_argument("--map-proc", type=int, default=32,
                    help="datasets.map workers; 8 quoted 1h34m to tokenise 13,404 "
                         "full texts on this box")
    ap.add_argument("--limit-train", type=int, default=0, help="smoke test")
    ap.add_argument("--limit-eval", type=int, default=0)
    ap.add_argument("--val-subsample", type=int, default=400,
                    help="papers used for per-epoch checkpoint selection; generating "
                         "over all 3,524 val papers three times costs ~6.6 h per model "
                         "and only picks one of three checkpoints. 0 = use all.")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--input-mode", default="led16384",
                    choices=["led16384", "chars10k"],
                    help="led16384 = the published LED input; chars10k = the "
                         "zero-shot attempt-1 input string")
    ap.add_argument("--budget-chars", type=int, default=10000)
    ap.add_argument("--test-all-venues", action="store_true",
                    help="evaluate on the whole test split rather than NeurIPS+ICLR only; "
                         "used for the mixed-era model the instruct doc asks for")
    args = ap.parse_args()

    import numpy as np
    import torch
    from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              DataCollatorForSeq2Seq)
    from datasets import Dataset
    from common.corpus import load_corpus, load_split, V1, SEED, ERA_VENUES
    from common.metrics import to_string, compute_rouge

    OUT = args.outdir or f"{V1}/10_finetune/{args.task}_{args.train_era}"
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

    corpus = load_corpus(with_text=True)
    split = load_split()
    rf = REF_FIELD[args.task]
    if args.test_all_venues:
        pool = [p for p in corpus if p.get(rf)]
        print(f"[data] ALL-venue papers with a {args.task} target: {len(pool)}", flush=True)
    else:
        pool = [p for p in corpus if p["venue"] in ERA_VENUES and p.get(rf)]
        print(f"[data] NeurIPS+ICLR papers with a {args.task} target: {len(pool)}", flush=True)

    tr = [p for p in pool if split.get(p["id"]) == "train"]
    va = [p for p in pool if split.get(p["id"]) == "val"]
    te = [p for p in pool if split.get(p["id"]) == "test"]
    pre_tr = [p for p in tr if p["era"] == "pre"]
    post_tr = [p for p in tr if p["era"] == "post"]
    print(f"[data] train pre={len(pre_tr)} post={len(post_tr)} val={len(va)} test={len(te)}",
          flush=True)

    rng = random.Random(SEED)

    def strat_sample(items, n):
        if n >= len(items):
            return list(items)
        by = collections.defaultdict(list)
        for p in items:
            by[(p["venue"], p["year"])].append(p)
        out = []
        for k in sorted(by):
            g = sorted(by[k], key=lambda p: p["id"])
            rng.shuffle(g)
            take = round(n * len(by[k]) / len(items))
            out += g[:take]
        rng.shuffle(out)
        return out[:n]

    n_match = min(len(pre_tr), len(post_tr))
    if args.train_era == "pre":
        train = strat_sample(pre_tr, n_match)
    elif args.train_era == "post":
        train = strat_sample(post_tr, n_match)
    else:
        allt = [p for p in corpus if split.get(p["id"]) == "train" and p.get(rf)]
        train = strat_sample(allt, n_match)
    if args.limit_train:
        train = train[: args.limit_train]
    val = va if not args.limit_eval else va[: args.limit_eval]
    if args.val_subsample and len(val) > args.val_subsample:
        val = strat_sample(val, args.val_subsample)
        print(f"[data] val subsampled to {len(val)} for checkpoint selection "
              f"(stratified by venue x year, seed {SEED})", flush=True)
    test = te if not args.limit_eval else te[: args.limit_eval]
    print(f"[data] matched train size per era = {n_match}; using {len(train)} "
          f"({args.train_era}); val={len(val)} test={len(test)}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)

    model.generation_config.num_beams = 1
    model.generation_config.do_sample = False
    model.generation_config.max_length = GEN_MAX[args.task]
    for k in ("num_beams", "max_length", "do_sample", "early_stopping",
              "no_repeat_ngram_size", "length_penalty"):
        if hasattr(model.config, k):
            try:
                delattr(model.config, k)
            except Exception:
                setattr(model.config, k, None)

    n_trunc = 0

    def prep(items, with_labels=True):
        nonlocal n_trunc
        src, tgt, ids = [], [], []
        for p in items:
            if args.input_mode == "chars10k":
                t, cut = smart_truncate_chars(p.get("full_text") or "",
                                              args.budget_chars)
            else:
                t, cut = front_back(p.get("full_text") or "", tok, MAX_INPUT - 2)
            n_trunc += cut
            src.append(t)
            tgt.append(to_string(p.get(rf)))
            ids.append(p["id"])
        d = {"src": src, "tgt": tgt, "id": ids}
        return Dataset.from_dict(d)

    def tokenize(batch):
        mi = tok(batch["src"], max_length=MAX_INPUT, truncation=True, padding=False)
        lb = tok(text_target=batch["tgt"], max_length=GEN_MAX[args.task],
                 truncation=True, padding=False)
        mi["labels"] = lb["input_ids"]

        return mi

    print("[prep] tokenising train/val/test", flush=True)
    ds_tr = prep(train).map(tokenize, batched=True, batch_size=32,
                            remove_columns=["src", "tgt", "id"], num_proc=args.map_proc)
    ds_va = prep(val).map(tokenize, batched=True, batch_size=32,
                          remove_columns=["src", "tgt", "id"],
                          num_proc=min(args.map_proc, 8))
    print(f"[prep] input_mode={args.input_mode}: {n_trunc} inputs were truncated "
          f"({n_trunc/(len(train)+len(val))*100:.1f}% of train+val)", flush=True)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        preds = np.where(preds != -100, preds, tok.pad_token_id)
        labels = np.where(labels != -100, labels, tok.pad_token_id)
        dp = tok.batch_decode(preds, skip_special_tokens=True)
        dl = tok.batch_decode(labels, skip_special_tokens=True)
        rl = [compute_rouge(a, b)["rougeL"] for a, b in zip(dp, dl)]
        return {"rougeL": float(np.mean(rl))}

    class LedCollator(DataCollatorForSeq2Seq):

        def __call__(self, features, return_tensors=None):
            batch = super().__call__(features, return_tensors=return_tensors)
            gam = torch.zeros_like(batch["input_ids"])
            gam[:, 0] = 1
            batch["global_attention_mask"] = gam
            return batch

    targs = Seq2SeqTrainingArguments(
        output_dir=f"{OUT}/ckpt",
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=args.eval_bs,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        predict_with_generate=True,
        generation_max_length=GEN_MAX[args.task],
        generation_num_beams=1,
        bf16=True,
        logging_steps=50,
        report_to=[],
        seed=SEED,
        dataloader_num_workers=4,
    )
    trainer = Seq2SeqTrainer(
        model=model, args=targs, train_dataset=ds_tr, eval_dataset=ds_va,
        data_collator=LedCollator(tok, model=model, padding="longest"),
        compute_metrics=compute_metrics,
    )
    print(f"[train] start: {len(ds_tr)} examples, "
          f"effective batch {args.bs*args.grad_accum}, {args.epochs} epochs", flush=True)
    trainer.train()
    hist = [h for h in trainer.state.log_history if "eval_rougeL" in h]
    json.dump(hist, open(f"{OUT}/eval_history.json", "w"), indent=2)
    print(f"[train] per-epoch val ROUGE-L: "
          f"{[round(h['eval_rougeL'],4) for h in hist]}", flush=True)
    print(f"[train] best checkpoint: {trainer.state.best_model_checkpoint}", flush=True)

    model.eval()
    dev = next(model.parameters()).device
    for test_era in ("pre", "post"):
        sel = [p for p in test if p["era"] == test_era]
        out_path = f"{OUT}/gen_test_{test_era}.jsonl"
        print(f"[infer] test_era={test_era} n={len(sel)} -> {out_path}", flush=True)
        t1 = time.time()
        with open(out_path, "w") as f:
            B = args.eval_bs
            for i in range(0, len(sel), B):
                chunk = sel[i:i + B]
                texts = [(smart_truncate_chars(p.get("full_text") or "",
                                               args.budget_chars)[0]
                          if args.input_mode == "chars10k"
                          else front_back(p.get("full_text") or "", tok,
                                          MAX_INPUT - 2)[0]) for p in chunk]
                enc = tok(texts, max_length=MAX_INPUT, truncation=True,
                          padding=True, return_tensors="pt").to(dev)
                gam = torch.zeros_like(enc["input_ids"])
                gam[:, 0] = 1
                with torch.no_grad():
                    gen = model.generate(**enc, global_attention_mask=gam,
                                         max_new_tokens=GEN_MAX[args.task],
                                         num_beams=1, do_sample=False)
                dec = tok.batch_decode(gen, skip_special_tokens=True)
                for p, g in zip(chunk, dec):
                    f.write(json.dumps({
                        "id": p["id"],
                        "system": f"LED_{args.train_era}train_{args.input_mode}",
                        "condition": f"test_{test_era}", "venue": p["venue"],
                        "year": p["year"], "era": p["era"],
                        f"gen_{'abstract' if args.task=='abs' else args.task}": g,
                        "gen_abstract": g if args.task == "abs" else "",
                        "gen_contrib": g if args.task == "contrib" else "",
                        "gen_tldr": g if args.task == "tldr" else "",
                    }, ensure_ascii=False) + "\n")
                if i == 0:
                    print(f"[infer] example: {dec[0][:300]!r}", flush=True)
                if (i // B) % 20 == 0:
                    done = i + len(chunk)
                    el = time.time() - t1
                    print(f"[infer] {done}/{len(sel)} {el:.0f}s "
                          f"ETA {(len(sel)-done)/max(done/max(el,1e-9),1e-9)/60:.1f} min",
                          flush=True)
        print(f"[infer] {test_era} done in {time.time()-t1:.0f}s", flush=True)

    json.dump({"model": MODEL, "task": args.task, "train_era": args.train_era,
               "input_mode": args.input_mode, "budget_chars": args.budget_chars,
               "lr": args.lr, "epochs": args.epochs, "bs": args.bs,
               "grad_accum": args.grad_accum, "max_input": MAX_INPUT,
               "gen_max_new_tokens": GEN_MAX[args.task], "decoding": "greedy",
               "n_train": len(train), "n_match_per_era": n_match,
               "test_all_venues": args.test_all_venues,
               "n_val_used_for_checkpoint_selection": len(val),
               "n_val_total": len(va), "n_test": len(test),
               "pct_train_val_truncated": n_trunc / (len(train) + len(val)) * 100,
               "seed": SEED}, open(f"{OUT}/run_config.json", "w"), indent=2)
    print(f"[done] total {time.time()-t0:.0f}s -> {OUT}")

if __name__ == "__main__":
    main()
