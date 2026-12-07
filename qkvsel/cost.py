"""What split serving (design B) costs against the reader reading the whole context: wall-clock and GPU memory, per
sample, with the reader in plain HF attention (sdpa; no masks, no selection hooks), as it would be served.

    python -m qkvsel.cost --data 'data/lme/*.jsonl' --limit 20 --scorer rrevst=enc:results/encoders/rrevst \
        --cp 0.999 --budget 4096 --out results/cost/c1.jsonl
    python -m qkvsel.cost --summary results/cost/c1.jsonl

Per sample, three timed steps (CUDA-synchronized, after one warm-up sample that is not recorded):
  select   the selector reads the context and the question and picks sentences (score_<name>:sent:s<sink>:cp<x> with
           --budget as the cap, 0 = no cap): the 4B tokenization it selects in, the encoder pass(es), the cutoff,
           and the selected text. On --selector_device.
  full     the reader reads the whole context + question: prefill alone (time to first token), then greedy decode of
           exactly --new_tokens tokens (generate with min = max, so both arms decode the same amount).
  sel      the reader reads only the selected text (positions renumbered, as @renum) + question, the same way.
The reader is --reader (default the 4B; any HF causal LM, e.g. a 70B over --reader_gpus 0 1). A Qwen-format reader
gets the oracle's prompt (USER + context + query + ASSISTANT + answer prefix), others their own chat template. The
answer text is kept (pred_full / pred_sel) but not scored here: accuracy comes from the oracle runs.
Peak memory is the reader's GPUs' max_memory_allocated during each generate, minus the weights.
A sample whose full read runs out of memory is recorded with full_oom (the selection arm still runs).
"""
import argparse
import glob
import json
import os
import statistics
import time
from collections import defaultdict

import numpy as np
import torch

from qkvsel import data, model as qmodel, scorers as qscorers, selection


def sync(devices):
    for d in devices:
        if str(d).startswith("cuda"):
            torch.cuda.synchronize(d)


def load_reader(name, gpus, dtype):
    """(model, tokenizer, devices) with plain sdpa attention; several GPUs: device_map auto over them only."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    kw = dict(dtype=dtype, attn_implementation="sdpa")
    if torch.cuda.is_available() and len(gpus) > 1:  # split over GPUs: needs accelerate
        kw["device_map"] = "auto"
        kw["max_memory"] = {g: torch.cuda.get_device_properties(g).total_memory for g in gpus}
    # a multimodal checkpoint (Qwen3.5: weights under model.language_model) loads as the oracle loads it
    multimodal = hasattr(AutoConfig.from_pretrained(name), "vision_config")
    model = (AutoModelForImageTextToText if multimodal else AutoModelForCausalLM).from_pretrained(name, **kw)
    if torch.cuda.is_available() and len(gpus) == 1:
        model = model.to(f"cuda:{gpus[0]}")
    devices = [f"cuda:{g}" for g in gpus] if torch.cuda.is_available() else ["cpu"]
    return model.eval(), AutoTokenizer.from_pretrained(name), devices


def prompt_ids(tok, context, sample):
    if "<|im_start|>" in tok.get_vocab():
        text = qmodel.USER + context + sample["query"] + qmodel.ASSISTANT + sample["answer_prefix"]
    else:
        text = tok.apply_chat_template([{"role": "user", "content": context + sample["query"]}], tokenize=False,
                                       add_generation_prompt=True) + sample["answer_prefix"]
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids


def mem_reset(devices):
    for d in devices:
        if str(d).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(d)
    return sum(torch.cuda.memory_allocated(d) for d in devices if str(d).startswith("cuda"))


def mem_peak(devices):
    return sum(torch.cuda.max_memory_allocated(d) for d in devices if str(d).startswith("cuda"))


@torch.no_grad()
def read(model, tok, devices, ids, new_tokens):
    """(prefill_s, generate_s, peak bytes above the weights, answer). Prefill = one forward over the prompt."""
    ids = ids.to(model.device)
    base = mem_reset(devices)
    sync(devices)
    t = time.time()
    model(input_ids=ids, use_cache=True, logits_to_keep=1)
    sync(devices)
    prefill = time.time() - t
    t = time.time()
    out = model.generate(ids, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    sync(devices)
    gen = time.time() - t
    return prefill, gen, mem_peak(devices) - base, tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def select(sc, tok4b, sample, cp, budget, sink):
    """The selected text: whole sentences by the selector's mass until cp of it (budget = cap, 0 = none), in context
    order, joined as the 4B's tokens are under @renum. Returns (text, kept 4B tokens, context 4B tokens)."""
    ctx = sample["context"]
    _, off = qscorers.target_offsets(tok4b, ctx, qmodel.USER)
    sid = selection.sentence_ids(ctx, off)
    s = torch.from_numpy(np.asarray(sc.score_tokens(sample, off), dtype=np.float32))[None]
    keep = selection.sent_keep(s, torch.from_numpy(sid), budget, sink=sink, cp=cp)[0].numpy()
    return kept_text(ctx, off, keep), int(keep.sum()), len(off)


def kept_text(ctx, off, keep):
    """The context text of the kept tokens, in order, joined as their token ids are under @renum."""
    pieces, start, end = [], None, None
    for (b, e), k in zip(off, keep):
        if not k:
            continue
        if start is not None and b <= end:
            end = max(end, e)
        else:
            if start is not None:
                pieces.append(ctx[start:end])
            start, end = b, e
    if start is not None:
        pieces.append(ctx[start:end])
    return "".join(pieces)


def summary(paths):
    lines = [json.loads(x) for p in paths for x in open(p)]
    g = defaultdict(list)
    for x in lines:
        g[x["task"], x["target_length"], x["selector"], x["cp"], x["budget"]].append(x)
    med = statistics.median
    print(f"{'task@length  selector cp/cap':40s} {'n':>3s} {'ctx':>7s} {'kept':>6s} | {'select':>6s} {'ttft full':>9s} {'ttft B':>7s} "
          f"{'x':>5s} | {'total full':>10s} {'total B':>8s} {'x':>5s} | {'mem full':>8s} {'mem B':>6s} (GB)  oom")
    for (task, length, sel, cp, cap), xs in sorted(g.items()):
        ok = [x for x in xs if not x.get("full_oom")]
        ttft_b = [x["select_s"] + x["sel_prefill_s"] for x in xs]
        tot_b = [x["select_s"] + x["sel_gen_s"] for x in xs]
        if ok:
            ttft_f, tot_f = med([x["full_prefill_s"] for x in ok]), med([x["full_gen_s"] for x in ok])
            mem_f = f"{med([x['full_mem'] for x in ok]) / 2**30:8.1f}"
            sp1 = med([x["full_prefill_s"] / (x["select_s"] + x["sel_prefill_s"]) for x in ok])
            sp2 = med([x["full_gen_s"] / (x["select_s"] + x["sel_gen_s"]) for x in ok])
            f1, f2, s1, s2 = f"{ttft_f:9.2f}", f"{tot_f:10.2f}", f"{sp1:5.1f}", f"{sp2:5.1f}"
        else:
            f1, f2, s1, s2, mem_f = f"{'oom':>9s}", f"{'oom':>10s}", f"{'-':>5s}", f"{'-':>5s}", f"{'oom':>8s}"
        print(f"{f'{task}@{length}  {sel} {cp:g}/{cap or "none"}':40s} {len(xs):3d} {med([x['ctx_tokens'] for x in xs]):7.0f} "
              f"{med([x['kept_tokens'] for x in xs]):6.0f} | {med([x['select_s'] for x in xs]):6.2f} {f1} "
              f"{med(ttft_b):7.2f} {s1} | {f2} {med(tot_b):8.2f} {s2} | {mem_f} "
              f"{med([x['sel_mem'] for x in xs]) / 2**30:6.1f}       {len(xs) - len(ok)}")
    print("medians; x = per-sample speedup (full / (select + selection read)); ttft = time to first token "
          "(prefill; B adds the selector); total = prefill + decode of the same number of tokens; mem = reader peak "
          "above its weights")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+")
    ap.add_argument("--summary", nargs="+", help="cost jsonl files: print the medians per task@length and stop")
    ap.add_argument("--limit", type=int, default=20, help="samples per data file")
    ap.add_argument("--scorer", help="name=spec (qkvsel.scorers.load), the selector")
    ap.add_argument("--cp", type=float, default=0.999)
    ap.add_argument("--budget", type=int, default=4096, help="the cutoff's token cap; 0 = no cap")
    ap.add_argument("--sink", type=int, default=4)
    ap.add_argument("--reader", default=qmodel.MODEL_ID)
    ap.add_argument("--reader_gpus", type=int, nargs="+", default=[0])
    ap.add_argument("--selector_device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--new_tokens", type=int, default=32, help="tokens decoded by both arms")
    ap.add_argument("--no_full", action="store_true", help="skip the full read (e.g. a reader that cannot hold it)")
    ap.add_argument("--out", default="results/cost/cost.jsonl")
    args = ap.parse_args()
    if args.summary:
        return summary(args.summary)
    if not args.data or not args.scorer:
        raise SystemExit("--data and --scorer are needed (or --summary)")
    from transformers import AutoTokenizer
    samples = []
    for p in sorted({p for g in args.data for p in glob.glob(g)}):
        samples += data.load_samples([p])[: args.limit]
    name, spec = args.scorer.split("=", 1)
    sc = qscorers.load(spec, args.selector_device)
    tok4b = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    dtype = qmodel.default_dtype("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, devices = load_reader(args.reader, args.reader_gpus, dtype)
    selection.CTL.active = False
    sel_devices = [args.selector_device]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    print(f"reader {args.reader} on {devices}, selector {name} on {args.selector_device}, cp {args.cp}, "
          f"cap {args.budget or 'none'}, {len(samples)} samples", flush=True)
    with open(args.out, "a") as f:
        for i, s in enumerate([samples[0]] + samples):  # the first pass warms up kernels and allocators
            sync(sel_devices)
            t = time.time()
            text, kept, n = select(sc, tok4b, s, args.cp, args.budget, args.sink)
            sync(sel_devices)
            select_s = time.time() - t
            line = {"id": s["id"], "task": s["task"], "target_length": s.get("target_length"), "ctx_tokens": n,
                    "kept_tokens": kept, "selector": name, "cp": args.cp, "budget": args.budget,
                    "reader": args.reader, "new_tokens": args.new_tokens, "select_s": round(select_s, 4)}
            ids = prompt_ids(tok, text, s)
            p, g, m, pred = read(model, tok, devices, ids, args.new_tokens)
            line.update(sel_prompt_tokens=ids.shape[1], sel_prefill_s=round(p, 4), sel_gen_s=round(g, 4), sel_mem=m,
                        pred_sel=pred)
            if not args.no_full:
                ids = prompt_ids(tok, s["context"], s)
                line["full_prompt_tokens"] = ids.shape[1]
                try:
                    p, g, m, pred = read(model, tok, devices, ids, args.new_tokens)
                    line.update(full_prefill_s=round(p, 4), full_gen_s=round(g, 4), full_mem=m, pred_full=pred)
                except torch.cuda.OutOfMemoryError:
                    line["full_oom"] = True
                    torch.cuda.empty_cache()
            else:
                line["full_oom"] = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if i == 0:
                continue
            f.write(json.dumps(line) + "\n")
            f.flush()
            full = "oom" if line.get("full_oom") else f"{line['full_prefill_s']:.2f}s / {line['full_gen_s']:.2f}s"
            print(f"[{i}/{len(samples)}] {s['id']} ctx={n} kept={kept} select {select_s:.2f}s | selection "
                  f"{line['sel_prefill_s']:.2f}s / {line['sel_gen_s']:.2f}s | full {full}", flush=True)
    summary([args.out])


if __name__ == "__main__":
    main()
