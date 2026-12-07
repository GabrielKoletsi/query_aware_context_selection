"""Design B with a large reader served by vLLM: accuracy (the reader on the whole context vs on the selection vs on
the gold evidence, scored as the oracle scores) and throughput (the same requests, batched, full vs selected prompts).

    # 1. the selector picks the text (one GPU, the project venv)
    python -m qkvsel.serve prompts --data 'data/lme/*.jsonl' --spans data/lme/spans.json \
        --scorer rrevst=enc:results/encoders/rrevst --cp 0.999 --budget 4096 --out results/serve/lme.jsonl
    # 2. the reader answers (vLLM, tensor parallel over the GPUs; a separate venv with vllm)
    python -m qkvsel.serve run --prompts results/serve/lme.jsonl --data 'data/lme/*.jsonl' \
        --model Qwen/Qwen3.5-122B-A10B-FP8 --tp 2 --out results/oracle/big_lme --judge --throughput 64
    python -m qkvsel.paired results/oracle/big_lme --ref full          # (and big_lme_judged)

prompts: per sample, the arms the reader will see, as context text: the selector's sentences
(score_<name>:sent:s<sink>:cp<x>, budget = cap, 0 = none; the policy is named as in the oracle, with @renum), and
with --spans the evidence alone (gold_sp:only:s<sink>@renum) and, where the spans file has it, gold_para (the
supporting paragraphs; for BABILong every story sentence, the bare-story ceiling). Gold arms are uncapped (budget 0).
Every arm keeps the first --sink tokens, as the oracle's :s<n> does. The full context is not stored (run reads it
from --data). Selection is exactly the oracle's (same 4B tokenization, sentence ids, scorer, cutoff).

run: one vLLM engine (prefix caching off, so no arm reuses another's prefill); greedy answers of each sample's
max_new_tokens for every arm, scored with data.score into <out>/shard0.jsonl in the oracle's line format (policy
"full" for the whole context), so qkvsel.paired runs on it unchanged. A Qwen-chat reader gets the oracle's prompt
(USER + context + query + ASSISTANT + answer prefix, thinking off); others their chat template. Prompts longer than
--max_model_len are skipped (counted). --judge: the reader also judges the lme_* predictions as qkvsel.judge does
(P(yes) > P(no) on its first token, from the top-20 logprobs) into <out>_judged/shard0.jsonl. --throughput N: N
samples of the longest --data length, all submitted at once (vLLM batches them), --out_tokens tokens each with EOS
ignored, once with the full prompts and once with the selected ones; wall time, requests/s, tokens/s and the engine's
KV capacity into <out>/throughput.json.
"""
import argparse
import glob
import json
import os
import time

from qkvsel import data

# the oracle's prompt (qkvsel.model.USER / ASSISTANT; repeated here so `run` needs neither torch nor the 4B code)
JUDGED = ("lme_", "lc_")  # tasks whose long answers the judge scores
USER = "<|im_start|>user\n"
ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def load_data(patterns):
    out = {}
    for p in sorted({p for g in patterns for p in glob.glob(g)}):
        for s in data.load_samples([p]):
            out[s["id"]] = s
    return out


# ----------------------------------------------------------------------------------------------------- prompts --
def select_batch(sc, tok4b, samples, cp, budget, sink):
    """The oracle's selection (score_<name>:sent:s<sink>:cp<x>, budget = cap) for several samples at once: one
    tokenizer call per tokenizer for all of them, their encoder windows sharing GPU batches
    (scorers.score_tokens_batch). Returns [(keep bool [n], 4B context-token offsets [n, 2])] and a time split."""
    import numpy as np
    import torch
    from qkvsel import scorers as qscorers, selection
    t0 = time.time()
    enc = tok4b([USER + s["context"] for s in samples], add_special_tokens=False, return_offsets_mapping=True)
    offs = [np.clip(np.asarray(o, dtype=np.int64).reshape(-1, 2) - len(USER), 0, len(s["context"]))
            for o, s in zip(enc.offset_mapping, samples)]
    sids = [selection.sentence_ids(s["context"], o) for s, o in zip(samples, offs)]
    t1 = time.time()
    scores = qscorers.score_tokens_batch(sc, samples, offs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t2 = time.time()
    keeps = [selection.sent_keep(torch.from_numpy(np.asarray(x, dtype=np.float32))[None], torch.from_numpy(sid),
                                 budget, sink=sink, cp=cp)[0].numpy() for x, sid in zip(scores, sids)]
    t3 = time.time()
    return list(zip(keeps, offs)), {"tokenize_sentences": t1 - t0, "score": t2 - t1, "cutoff": t3 - t2}


def prompts(args):
    from transformers import AutoTokenizer
    from qkvsel import model as qmodel, scorers as qscorers
    samples = []
    for p in sorted({p for g in args.data for p in glob.glob(g)}):
        samples += data.load_samples([p])[: args.limit]
    spans = {}
    for p in args.spans:
        with open(p) as f:
            spans.update(json.load(f))
    name, spec = args.scorer.split("=", 1)
    sc = qscorers.load(spec, args.device)
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    pol = f"score_{name}:sent:s{args.sink}:cp{args.cp:g}@renum"
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(x)["id"] for x in f}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a") as f:
        todo = [s for s in samples if s["id"] not in done and not s.get("mcq")]
        for b0 in range(0, len(todo), args.batch):
            group = todo[b0: b0 + args.batch]
            t = time.time()
            sel, _ = select_batch(sc, tok, group, args.cp, args.budget, args.sink)
            sel_s = (time.time() - t) / len(group)  # per request, batched
            for s, (keep, off) in zip(group, sel):
                write_row(f, s, keep, off, sel_s, pol, args, spans)
            if (b0 // args.batch + 1) % 10 == 0:
                print(f"  {b0 + len(group)}/{len(todo)}", flush=True)
    print(f"wrote {args.out}")


def write_row(f, s, keep, off, sel_s, pol, args, spans):
    import numpy as np
    from qkvsel import cost
    ctx = s["context"]
    arms = {pol: {"budget": args.budget, "text": cost.kept_text(ctx, off, keep), "kept": int(keep.sum())}}
    for g in ("gold_sp", "gold_para"):
        sp = (spans.get(s["id"]) or {}).get(g)
        if not sp:
            continue
        k = np.zeros(len(off), dtype=bool)
        k[: args.sink] = True
        for b, e in sp:
            k |= (off[:, 0] < e) & (off[:, 1] > b)
        arms[f"{g}:only:s{args.sink}@renum"] = {"budget": 0, "text": cost.kept_text(ctx, off, k),
                                                "kept": int(k.sum())}
    f.write(json.dumps({"id": s["id"], "bench": s.get("bench"), "task": s["task"],
                        "target_length": s.get("target_length"), "ctx_tokens": len(off),
                        "select_s": round(sel_s, 3), "select_batch": args.batch, "arms": arms}) + "\n")
    f.flush()


# ---------------------------------------------------------------------------------------------------- selbench --
def selbench(args):
    """Selector throughput: the same N requests (the longest length in --data) selected in batches of each
    --batches size; requests/s, the time split, and how many selections differ from batch 1 (bf16 noise)."""
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from qkvsel import model as qmodel, scorers as qscorers
    samples = []
    for p in sorted({p for g in args.data for p in glob.glob(g)}):
        samples += data.load_samples([p])
    longest = max(s.get("target_length") or 0 for s in samples)
    samples = [s for s in samples if (s.get("target_length") or 0) == longest][: args.n]
    name, spec = args.scorer.split("=", 1)
    sc = qscorers.load(spec, args.device)
    for stage in ([sc.stage1, sc.stage2] if isinstance(sc, qscorers.RerankScorer) else [sc]):
        stage.batch = args.win_batch
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    select_batch(sc, tok, samples[:2], args.cp, args.budget, args.sink)  # warm-up
    res, ref = {"n": len(samples), "target_length": longest, "scorer": name, "win_batch": args.win_batch,
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                "amp": str(qscorers.amp_dtype(args.device)).replace("torch.", ""), "batches": {}}, None
    for b in args.batches:
        split = {"tokenize_sentences": 0.0, "score": 0.0, "cutoff": 0.0}
        keeps = []
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        for b0 in range(0, len(samples), b):
            sel, sp = select_batch(sc, tok, samples[b0: b0 + b], args.cp, args.budget, args.sink)
            keeps += [k for k, _ in sel]
            split = {k: split[k] + v for k, v in sp.items()}
        dt = time.time() - t
        if ref is None:
            ref = keeps
            if args.save_keeps:  # the first batch size's selections, to compare another GPU / dtype against
                np.savez_compressed(args.save_keeps, **{s["id"]: k for s, k in zip(samples, keeps)})
            if args.compare:
                other = np.load(args.compare)
                common = [(k, other[s["id"]]) for s, k in zip(samples, keeps) if s["id"] in other.files]
                jac = [(a & c).sum() / max((a | c).sum(), 1) for a, c in common]
                res["compare"] = {"file": args.compare, "requests": len(common),
                                  "differ": sum(bool((a != c).any()) for a, c in common),
                                  "kept_overlap_min": round(float(min(jac)), 4) if jac else None,
                                  "kept_overlap_mean": round(float(np.mean(jac)), 4) if jac else None}
                print(f"against {args.compare}: {json.dumps(res['compare'])}", flush=True)
        r = {"requests_per_s": round(len(samples) / dt, 3), "s_per_request": round(dt / len(samples), 3),
             **{f"{k}_share": round(v / dt, 3) for k, v in split.items()},
             "differ_from_first": sum(bool((a != c).any()) for a, c in zip(keeps, ref)),
             "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None}
        res["batches"][b] = r
        print(f"batch {b:3d}: {json.dumps(r)}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {args.out}")


# --------------------------------------------------------------------------------------------------------- run --
def make_prompt(tok, context, sample):
    if "<|im_start|>" in tok.get_vocab():
        return USER + context + sample["query"] + ASSISTANT + sample["answer_prefix"]
    msgs = [{"role": "user", "content": context + sample["query"]}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text + sample["answer_prefix"]


def requests(rows, samples, tok, max_len):
    """[(row, policy, budget, prompt, kept_fraction)] for every arm of every row, full first; plus the skip count."""
    out, skipped = [], 0
    for r in rows:
        s = samples[r["id"]]
        arms = [("full", None, s["context"], 1.0)] + [
            (p, a["budget"], a["text"], a["kept"] / max(r["ctx_tokens"], 1)) for p, a in r["arms"].items()]
        for pol, budget, ctx, frac in arms:
            prompt = make_prompt(tok, ctx, s)
            if max_len and len(tok(prompt, add_special_tokens=False).input_ids) > max_len - s.get("max_new_tokens", 32):
                skipped += 1
                continue
            out.append((r, pol, budget, prompt, frac))
    return out, skipped


def evaluate(llm, sampling, rows, samples, tok, out, max_len):
    reqs, skipped = requests(rows, samples, tok, max_len)
    params = [sampling(temperature=0.0, max_tokens=samples[r["id"]].get("max_new_tokens", 32)) for r, *_ in reqs]
    t = time.time()
    outs = llm.generate([q[3] for q in reqs], params)
    print(f"generated {len(reqs)} answers in {time.time() - t:.0f}s ({skipped} prompts too long, skipped)", flush=True)
    lines = []
    for (r, pol, budget, _, frac), o in zip(reqs, outs):
        s = samples[r["id"]]
        pred = o.outputs[0].text
        lines.append({"id": r["id"], "bench": r.get("bench"), "task": r["task"], "target_length": r["target_length"],
                      "ctx_tokens": r["ctx_tokens"], "policy": pol, "budget": budget, "attended": round(frac, 5),
                      "pred": pred, "score": data.score(s, pred), "f1": data.f1(s, pred),
                      "prompt_tokens": len(o.prompt_token_ids or [])})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "shard0.jsonl"), "w") as f:
        for x in sorted(lines, key=lambda x: (x["id"], x["policy"] == "full")):  # full last, as the oracle writes
            f.write(json.dumps(x) + "\n")
    print(f"wrote {out}/shard0.jsonl: {len(lines)} lines")
    return lines


def judge(llm, sampling, lines, samples, tok, out):
    """The reader as LongMemEval's judge on the lme_* lines: yes if P(yes) > P(no) for its first token."""
    todo = sorted({(x["id"], x["pred"].strip()) for x in lines if x["task"].startswith(JUDGED)})
    if not todo:
        return
    prompts = []
    for sid, pred in todo:
        s = samples[sid]
        text = data.JUDGE_PROMPT.format(extra=data.JUDGE_EXTRA.get(s["task"], ""), q=s["question"],
                                        a=s["answer_full"], r=pred)
        prompts.append(make_prompt(tok, text, {"query": "", "answer_prefix": ""}))
    outs = llm.generate(prompts, sampling(temperature=0.0, max_tokens=1, logprobs=20))
    verdict = {}
    for key, o in zip(todo, outs):
        p = {"yes": 0.0, "no": 0.0}
        for lp in (o.outputs[0].logprobs or [{}])[0].values():
            w = (lp.decoded_token or "").strip().lower()
            if w in p:
                p[w] += 2.718281828 ** lp.logprob
        verdict[key] = float(p["yes"] > p["no"])
    out_j = out.rstrip("/") + "_judged"
    os.makedirs(out_j, exist_ok=True)
    agree = {}
    with open(os.path.join(out_j, "shard0.jsonl"), "w") as f:
        for x in lines:
            if x["task"].startswith(JUDGED):
                v = verdict[x["id"], x["pred"].strip()]
                if samples[x["id"]].get("keyed"):
                    agree.setdefault(x["task"], []).append(v == x["score"])
                x = {**x, "score_key": x["score"], "score": v}
            f.write(json.dumps(x) + "\n")
    print(f"judged {len(todo)} distinct predictions; wrote {out_j}/shard0.jsonl")
    for t, a in sorted(agree.items()):
        print(f"  {t}: judge agrees with the answer-key score on {sum(a) / len(a):.3f} of {len(a)} keyed lines")


def _cache_counts(llm):
    """(prefix-cache hits, queries) in tokens from the engine's metrics, or None where the engine has none."""
    try:
        m = {x.name: x.value for x in llm.get_metrics() if hasattr(x, "value")}
        return m["vllm:prefix_cache_hits"], m["vllm:prefix_cache_queries"]
    except Exception:
        return None


def _reset_cache(llm):
    try:
        llm.reset_prefix_cache()
    except AttributeError:
        pass


def _timed(llm, ps, params):
    t = time.time()
    outs = llm.generate(ps, params)
    return outs, max(time.time() - t, 1e-9)


def throughput(llm, sampling, rows, samples, tok, n, out_tokens, max_len, out, warm=False, warm_batch=0):
    """full (cold: nothing cached), sel (the selection; never cacheable, it depends on the query) and, with warm,
    full_warm: each context's prefix (everything before the query) already in the engine's prefix cache, as for a
    follow-up question in a chat whose history the server kept. Only as many contexts as the KV pool holds can be
    resident, so full_warm runs in groups of warm_batch (0: what the pool holds): each group's prefixes are
    prefilled (untimed, reported as populate_s), then its full prompts are timed."""
    longest = max(r["target_length"] or 0 for r in rows)
    pick = [r for r in rows if (r["target_length"] or 0) == longest][:n]
    sel = [p for p in pick[0]["arms"] if p.startswith("score_")][0]
    res = {"n": len(pick), "target_length": longest, "out_tokens": out_tokens, "policy": sel}
    sel_s = [r["select_s"] for r in pick if r.get("select_s")]
    if sel_s:  # the selector's own cost (prompts step, per request in its --batch, one GPU), not in the reader's time
        res["select_s_mean"] = round(sum(sel_s) / len(sel_s), 3)
        res["selector_requests_per_s"] = round(len(sel_s) / sum(sel_s), 3)
    try:  # the engine's KV pool, where the engine exposes it
        cc = llm.llm_engine.vllm_config.cache_config
        res["kv_blocks"], res["block_size"] = cc.num_gpu_blocks, cc.block_size
    except AttributeError:
        pass
    params = sampling(temperature=0.0, max_tokens=out_tokens, min_tokens=out_tokens, ignore_eos=True)
    llm.generate([make_prompt(tok, "warm-up", {"query": "", "answer_prefix": ""})], params)
    fits = lambda k: not max_len or k + out_tokens <= max_len  # noqa: E731
    secs = {}
    for arm in ("full", "sel"):
        ps = [make_prompt(tok, samples[r["id"]]["context"] if arm == "full" else r["arms"][sel]["text"],
                          samples[r["id"]]) for r in pick]
        ptok = [len(tok(p, add_special_tokens=False).input_ids) for p in ps]
        ps = [p for p, k in zip(ps, ptok) if fits(k)]
        ptok = [k for k in ptok if fits(k)]
        _reset_cache(llm)  # cold: no arm or earlier pass reuses a prefill
        outs, dt = _timed(llm, ps, params)
        secs[arm] = dt
        gen = sum(len(o.outputs[0].token_ids) for o in outs)
        res[arm] = {"requests": len(ps), "prompt_tokens": sum(ptok), "output_tokens": gen, "seconds": round(dt, 2),
                    "requests_per_s": round(len(ps) / dt, 3), "output_tokens_per_s": round(gen / dt, 1),
                    "total_tokens_per_s": round((gen + sum(ptok)) / dt, 1)}
        if res.get("kv_blocks"):
            res[arm]["max_concurrency"] = round(res["kv_blocks"] * res["block_size"] /
                                                (sum(ptok) / max(len(ptok), 1) + out_tokens), 1)
        print(f"throughput {arm}: {json.dumps(res[arm])}", flush=True)
    if warm:
        full_ids, pre_ids = [], []
        for r in pick:
            s = samples[r["id"]]
            p = make_prompt(tok, s["context"], s)
            ids = tok(p, add_special_tokens=False).input_ids
            if not fits(len(ids)):
                continue
            head = tok(p[: p.index(s["context"]) + len(s["context"])], add_special_tokens=False).input_ids
            k = 0
            while k < min(len(ids), len(head)) and ids[k] == head[k]:
                k += 1
            full_ids.append(ids)
            pre_ids.append(ids[:k])
        w = warm_batch or max(1, int(0.9 * res["full"].get("max_concurrency", 1)))  # leave room for decode
        one = sampling(temperature=0.0, max_tokens=1)
        before, dt, pop, gen = _cache_counts(llm), 0.0, 0.0, 0
        _reset_cache(llm)
        for g in range(0, len(full_ids), w):
            _, t_pop = _timed(llm, [{"prompt_token_ids": x} for x in pre_ids[g: g + w]], one)
            outs, t = _timed(llm, [{"prompt_token_ids": x} for x in full_ids[g: g + w]], params)
            pop, dt = pop + t_pop, dt + t
            gen += sum(len(o.outputs[0].token_ids) for o in outs)
        after = _cache_counts(llm)
        secs["full_warm"] = dt
        ptok = sum(map(len, full_ids))
        res["full_warm"] = {"requests": len(full_ids), "prompt_tokens": ptok, "cached_prefix_tokens": sum(map(len, pre_ids)),
                            "group": w, "output_tokens": gen, "seconds": round(dt, 2), "populate_s": round(pop, 2),
                            "requests_per_s": round(len(full_ids) / dt, 3), "output_tokens_per_s": round(gen / dt, 1)}
        if before and after and after[1] > before[1]:  # hits over queries, populate passes included
            res["full_warm"]["cache_hit_rate"] = round((after[0] - before[0]) / (after[1] - before[1]), 3)
        print(f"throughput full_warm: {json.dumps(res['full_warm'])}", flush=True)
        if secs["full_warm"] > 0.67 * secs["full"]:
            print("WARNING: full_warm is not much faster than full (cold); the prefix cache may be off or not reused "
                  "(check cache_hit_rate, and whether this vLLM caches prefixes for hybrid models)", flush=True)
        res["speedup_vs_warm"] = round(secs["full_warm"] / secs["sel"], 2)
    res["speedup"] = round(secs["full"] / secs["sel"], 2)
    if sel_s:  # selector and reader on separate GPUs, pipelined: the slower one sets the rate
        res["pipeline_requests_per_s"] = min(res["selector_requests_per_s"], res["sel"]["requests_per_s"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "throughput.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {out}/throughput.json: the reader {res['speedup']}x faster with the selection than full cold"
          + (f", {res['speedup_vs_warm']}x than full warm" if warm else "")
          + (f"; the selector alone {res['selector_requests_per_s']} requests/s against the reader's "
             f"{res['sel']['requests_per_s']} (full: {res['full']['requests_per_s']})" if sel_s else ""))


def run(args, llm=None, sampling=None):
    if llm is None:
        # FlashInfer's top-k sampler JIT-compiles with nvcc at the first request: a crash on nodes without a CUDA
        # toolkit. vLLM's torch sampler gives the same greedy answers
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        extra = {}
        import shutil
        if not (shutil.which("nvcc") or os.environ.get("CUDA_HOME") or os.path.isdir("/usr/local/cuda")):
            # no CUDA toolkit (bigTiger): every path that JIT-compiles with nvcc must be off. With tp > 1 on H100
            # vLLM 0.32 uses FlashInfer's all-reduce and its all-reduce + RMSNorm fusion pass, both compiled at
            # start-up (check 315252 died there); DeepGEMM compiles its FP8 kernels (check 315056). The
            # replacements (custom all-reduce / NCCL, unfused RMSNorm, CUTLASS FP8) are prebuilt
            for k in ("VLLM_ALLREDUCE_USE_FLASHINFER", "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
                      "VLLM_USE_DEEP_GEMM", "VLLM_MOE_USE_DEEP_GEMM"):
                os.environ.setdefault(k, "0")
            extra["compilation_config"] = {"pass_config": {"fuse_allreduce_rms": False}}
            print("no CUDA toolkit: FlashInfer all-reduce, its RMSNorm fusion and DeepGEMM are off", flush=True)
        from vllm import LLM, SamplingParams
        sampling = SamplingParams
        llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=args.warm,
                  kv_cache_dtype=args.kv_cache_dtype, trust_remote_code=args.trust_remote_code, **extra)
    tok = llm.get_tokenizer()
    samples = load_data(args.data)
    with open(args.prompts) as f:
        rows = [json.loads(x) for x in f]
    rows = [r for r in rows if r["id"] in samples]
    if not rows:
        raise SystemExit(f"no rows of {args.prompts} are samples of {args.data}")
    print(f"{len(rows)} samples, reader {args.model}", flush=True)
    if not args.no_eval:
        lines = evaluate(llm, sampling, rows, samples, tok, args.out, args.max_model_len)
        if args.judge:
            judge(llm, sampling, lines, samples, tok, args.out)
    if args.throughput:
        throughput(llm, sampling, rows, samples, tok, args.throughput, args.out_tokens, args.max_model_len, args.out,
                   args.warm, args.warm_batch)


def main(argv=None, llm=None, sampling=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prompts")
    a.add_argument("--data", nargs="+", required=True)
    a.add_argument("--spans", nargs="*", default=[])
    a.add_argument("--scorer", required=True, help="name=spec (qkvsel.scorers.load)")
    a.add_argument("--cp", type=float, default=0.999)
    a.add_argument("--budget", type=int, default=4096, help="the cutoff's cap; 0 = none")
    a.add_argument("--sink", type=int, default=4)
    a.add_argument("--limit", type=int, default=None, help="samples per data file")
    a.add_argument("--device", default="cuda")
    a.add_argument("--batch", type=int, default=8, help="requests selected together")
    a.add_argument("--out", required=True)
    c = sub.add_parser("selbench")
    c.add_argument("--data", nargs="+", required=True)
    c.add_argument("--scorer", required=True)
    c.add_argument("--n", type=int, default=64, help="requests (of the longest length)")
    c.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    c.add_argument("--win_batch", type=int, default=8, help="encoder windows per forward pass")
    c.add_argument("--cp", type=float, default=0.999)
    c.add_argument("--budget", type=int, default=4096)
    c.add_argument("--sink", type=int, default=4)
    c.add_argument("--device", default="cuda")
    c.add_argument("--out", required=True)
    c.add_argument("--save_keeps", help=".npz: the first batch size's kept-token masks, per sample id")
    c.add_argument("--compare", help=".npz from --save_keeps (another GPU / dtype): how many selections differ")
    b = sub.add_parser("run")
    b.add_argument("--prompts", required=True)
    b.add_argument("--data", nargs="+", required=True)
    b.add_argument("--model", required=True)
    b.add_argument("--tp", type=int, default=2)
    b.add_argument("--max_model_len", type=int, default=140000)
    b.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    b.add_argument("--trust_remote_code", action="store_true")
    b.add_argument("--kv_cache_dtype", default="auto", help="vLLM's KV cache dtype: auto, or fp8 on H100s (about "
                   "twice the requests resident; applies to every arm alike)")
    b.add_argument("--out", required=True)
    b.add_argument("--judge", action="store_true")
    b.add_argument("--no_eval", action="store_true", help="throughput only")
    b.add_argument("--throughput", type=int, default=0, help="requests per arm (0: skip)")
    b.add_argument("--out_tokens", type=int, default=128)
    b.add_argument("--warm", action="store_true", help="prefix caching on; throughput adds full_warm (cold arms reset "
                   "the cache first). Use with --no_eval: the accuracy run keeps caching off")
    b.add_argument("--warm_batch", type=int, default=0, help="contexts resident at once in full_warm (0: what the KV "
                   "pool holds)")
    args = ap.parse_args(argv)
    if args.cmd == "prompts":
        return prompts(args)
    if args.cmd == "selbench":
        return selbench(args)
    return run(args, llm, sampling)


if __name__ == "__main__":
    main()
