"""Oracle experiment: per sample, one full-attention run that records how much attention every context window gets
in every attention layer, then the same query under each selection policy and token budget.

    python -m qkvsel.oracle --data data/ruler_*_65536.jsonl --out results/oracle/run1 --shard 0 --num_shards 8

Writes, per shard,
    <out>/shard<i>.jsonl     one line per (sample, policy, budget): score, prediction, gold log-prob, attended fraction
    <out>/stats/<id>.npz     window stats of the full run: mass, mass_last, mass_t<tau>, max, mean as
                             [n_attn_layers, n_heads, n_windows]
    <out>/mass/<id>.npz      with --save_mass: the mass alone, summed over heads, [n_attn_layers, n_windows]
                             (--head_mass: per head, [n_attn_layers, n_heads, n_windows] float16)
    <out>/contrib/<id>.npz   with --save_contrib: the contribution gradients, [n_attn_layers, ctx_len] (per token)
--record_only runs only the full-attention pass (stats + full score), for offline scorer studies.
Policies take options (see selection.py), e.g. from_layer:7:max, from_layer:7:t0.5, from_layer:7:s2:r2, from_layer:7:w64.
Finished (sample) ids are skipped on restart, so a preempted task can simply be resubmitted.
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

from qkvsel import data, model as qmodel, scorers as qscorers, selection, selector as qselector
from qkvsel.selection import CTL

DEFAULT_POLICIES = ["oracle_layer", "oracle_sum", "from_layer:3", "from_layer:7", "from_layer:11", "from_layer:15",
                    "from_layer:19", "from_layer:23", "from_layer:27", "random", "recent"]


def gold_logprob(runner, cache, snap, q_ids, ref, batch=1):
    qmodel.restore(cache, snap, batch)
    CTL.record = False
    return runner.gold_logprob(cache, q_ids, runner.tok(ref, add_special_tokens=False).input_ids, batch)


def run_query(runner, cache, snap, sample, q_ids, batch=1, record=False, ref=None):
    """Restore the cache to the end of the context and answer the query in `batch` rows, row i under the i-th keep set
    given to CTL.set_keep. Returns one result dict per row.
    ref: the answer text to teacher-force for gold_logprob (generative tasks; None skips it)."""
    if sample.get("mcq"):
        letters = ["A", "B", "C", "D"]
        choice_ids = [runner.tok(x, add_special_tokens=False).input_ids[0] for x in letters]
        qmodel.restore(cache, snap, batch)
        CTL.record = record
        ans = letters.index(sample["answers"][0])
        return [dict(pred=letters[int(np.argmax(lp))], score=float(np.argmax(lp) == ans), gold_logprob=lp[ans],
                     choice_logprobs=lp) for lp in runner.choice_logprobs(cache, q_ids, choice_ids, batch)]
    qmodel.restore(cache, snap, batch)
    CTL.record = record
    preds = runner.greedy(cache, q_ids, sample.get("max_new_tokens", 32), batch)
    res = [dict(pred=p, score=data.score(sample, p), f1=data.f1(sample, p)) for p in preds]
    if ref is not None:
        for r, lp in zip(res, gold_logprob(runner, cache, snap, q_ids, ref, batch)):
            r["gold_logprob"] = lp
    return res


def contrib_grads(runner, cache, snap, q_ids, target_ids, ig_steps=0):
    """Per-token contribution [n_attn_layers, ctx_len] to the mean log-prob L of target_ids. ig_steps=0: dL/db at full
    attention (b: a bias on each context token's attention logits). Otherwise integrated gradients along the path on
    which every context token gets the same bias b from -B to 0 (its attention weight scaled by e^b), steps uniform in
    b: sum_k dL/db(b_k) * B / m at the midpoints. The baseline B = ln(ctx_len) + 8 hides the context from the attention
    layers (its total weight drops far below the prompt's); the path has to be log-spaced because the context only
    stops dominating the softmax once e^b * ctx_len is ~ the prompt length. Summed over tokens and layers it equals
    L(full attention) - L(baseline), up to the discretisation."""
    if not ig_steps:
        biases, db = [0.0], 1.0
    else:
        big = math.log(CTL.ctx_len) + 8
        db = big / ig_steps
        biases = [-big + (k + 0.5) * db for k in range(ig_steps)]
    acc = 0
    for b in biases:
        qmodel.restore(cache, snap)
        CTL.record = False
        CTL.set_keep({})
        _, g = runner.gold_grad(cache, q_ids, target_ids, alpha=math.exp(b))
        acc = acc + g * db
    qmodel.restore(cache, snap)  # drop the tail that still references the autograd graph
    return acc


def draft_scores(drafts, sample, ctx_ids, q_ids, window):
    """Run each draft model on the sample (the 4B's token ids: same tokenizer): the context prefill, then the prompt
    rows with the window mass recorded (the prompt only: a selector has to choose before any answer exists). Then,
    for a draft that is a whole model, its own greedy answer. Returns ({name: {draft layer: mass [n_heads,
    n_windows]}}, meta: each draft's selection time (draft_<name>_s: prefill + prompt pass) and own answer and score).
    Uses CTL, so it must run before the 4B's prefill."""
    mass, meta = {}, {}
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    for name, dr in drafts.items():
        sync()
        t = time.time()
        cache = dr.prefill(ctx_ids)
        snap = qmodel.snapshot(cache)
        CTL.start(len(ctx_ids), window)
        CTL.set_keep({})
        qmodel.restore(cache, snap)
        CTL.record = True
        dr.forward(cache, q_ids)
        CTL.record = False
        mass[name] = {l: CTL.stats[l]["mass"].clone() for l in dr.attn_layers}
        sync()
        meta[f"draft_{name}_s"] = round(time.time() - t, 2)
        if not getattr(dr, "truncated", False):
            res = run_query(dr, cache, snap, sample, q_ids)[0]
            meta.update({f"draft_{name}_pred": res["pred"], f"draft_{name}_score": res["score"]})
        del cache, snap
        CTL.ctx_kv = {}
    return mass, meta


def compressed_run(runner, sample, ctx_ids, q_ids, idx, mode, ref):
    """The whole model reads only the context tokens idx (a fresh prefill: DeltaNet layers included), then the prompt.
    mode orig: original positions, the prompt at the full context's end; renum: positions 0..len(idx)-1."""
    sub = [ctx_ids[i] for i in idx]
    if mode == "orig":
        cache = runner.prefill(sub, positions=idx, end=len(ctx_ids))
    else:
        cache = runner.prefill(sub)
    snap = qmodel.snapshot(cache)
    CTL.start(len(sub), 1)
    CTL.set_keep({})
    return run_query(runner, cache, snap, sample, q_ids, ref=ref)[0]


def span_indicators(runner, sample, ctx_ids, spans):
    """{name: float [ctx_len]}: 1 on the context tokens that overlap a character span of sample["context"]."""
    enc = runner.tok(qmodel.USER + sample["context"], add_special_tokens=False, return_offsets_mapping=True)
    assert enc.input_ids == ctx_ids, "context tokenization differs"
    off = np.asarray(enc.offset_mapping) - len(qmodel.USER)
    out = {}
    for name, ss in spans.items():
        ind = np.zeros(len(ctx_ids), dtype=np.float32)
        for b, e in ss:
            ind[(off[:, 1] > b) & (off[:, 0] < e)] = 1
        out[name] = torch.from_numpy(ind)
    return out


def assign_decoys(samples):
    """Give each generative sample of one data file (one task and length) a wrong answer for the contrib_decoy
    control: the answers of the next sample whose answers differ (cyclically)."""
    n = len(samples)
    for i, s in enumerate(samples):
        if s.get("mcq") or n < 2:
            continue
        for j in range(1, n):
            other = samples[(i + j) % n]["answers"]
            if {data.normalize(a) for a in other} != {data.normalize(a) for a in s["answers"]}:
                s["decoy"] = other
                break


def save_stats(path, runner, q_len):
    arrays = {}
    for key in CTL.stats[runner.attn_layers[0]]:
        if key == "rows":
            continue
        arrays[key] = torch.stack([CTL.stats[l][key] for l in runner.attn_layers]).cpu().numpy().astype(np.float32)
    arrays["mean"] /= q_len
    np.savez_compressed(path, attn_layers=np.array(runner.attn_layers), ctx_len=CTL.ctx_len, window=CTL.window,
                        q_len=q_len, **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="jsonl files (globs allowed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=qmodel.MODEL_ID)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="samples per data file")
    ap.add_argument("--window", type=int, default=32, help="tokens per window")
    ap.add_argument("--budgets", type=int, nargs="+", default=[1024, 2048, 4096, 8192],
                    help="context tokens kept; 0 = no cap, for the cp<x> policies only (the cutoff decides)")
    ap.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    ap.add_argument("--sink", type=int, default=0,
                    help="windows always kept at the start of the context (0: the scores pick them; run1 used 1)")
    ap.add_argument("--recent", type=int, default=0, help="windows always kept at the end of the context (run1 used 1)")
    ap.add_argument("--no_stats", action="store_true",
                    help="do not save the window stats (needed for --window 1: ~0.5 GB per 128k sample)")
    ap.add_argument("--save_mass", action="store_true",
                    help="save only the attention mass per layer and window, summed over heads, to <out>/mass/<id>.npz "
                         "(~4 MB per 128k sample at --window 1; for fitting selection filters offline)")
    ap.add_argument("--head_mass", action="store_true", help="--save_mass per query head (float16, 16x larger)")
    ap.add_argument("--save_contrib", action="store_true",
                    help="save the per-token contribution gradients (d log p(answer) / d attention bias, per attention "
                         "layer) to <out>/contrib/<id>.npz; computed anyway when a contrib policy runs")
    ap.add_argument("--ig_steps", type=int, default=16, help="integrated-gradient steps for contrib_ig*")
    ap.add_argument("--spans", nargs="+", default=[],
                    help="evidence spans per sample id (qkvsel.hotpot_spans, igdata, stdata) for the gold_* policies; "
                         "several files are merged")
    ap.add_argument("--record_only", action="store_true", help="only the full run: stats and full score")
    ap.add_argument("--no_gold", action="store_true", help="skip the teacher-forced gold log-prob pass")
    ap.add_argument("--batch", type=int, default=64,
                    help="(policy, budget) runs per batch: they share the context K/V and run as rows of one pass "
                         "(1: one at a time)")
    ap.add_argument("--selectors", nargs="+", default=[],
                    help="name=path of trained selectors (qkvsel.train_selector) for the learned_<name> policies; "
                         "needs --window 1")
    ap.add_argument("--drafts", nargs="+", default=[],
                    help="name=model of smaller models with the same tokenizer (e.g. d08=Qwen/Qwen3.5-0.8B) whose "
                         "attention to the context scores it for the draft_<name> policies, no training")
    ap.add_argument("--scorers", nargs="+", default=[],
                    help="name=spec of text-reading scorers (qkvsel.scorers: xprovence[:<window>], enc:<dir>, bm25[:<chunk>], "
                         "emb:<model>[:<chunk>]) for the "
                         "score_<name> policies; needs --window 1")
    ap.add_argument("--contrib_sum", action="store_true",
                    help="--save_contrib: save each gradient target summed over the attention layers, float16 [ctx_len] "
                         "(~16x smaller; all qkvsel.train_encoder needs)")
    ap.add_argument("--compress", nargs="+", default=[], choices=["orig", "renum"],
                    help="also rerun every (policy, budget) with the whole model reading only the selected context "
                         "tokens (the last attention layer's keep set, union over heads), then the prompt: a fresh "
                         "prefill, DeltaNet layers included. orig: the tokens keep their positions (gaps) and the "
                         "prompt starts at the full context's end; renum: positions 0..k-1. Lines: <policy>@<mode>")
    ap.add_argument("--min_new_tokens", type=int, default=0,
                    help="decode at least this many tokens (a sample's max_new_tokens is raised to it)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    # gradient targets to compute: the policy names in selection.CONTRIB that are run (--save_contrib: contrib)
    need = {p.split(":")[0] for p in args.policies} & set(selection.CONTRIB)
    if args.save_contrib:
        need.add("contrib")
    if need and args.no_gold:
        raise SystemExit("contrib policies and --save_contrib need the gold answer (drop --no_gold)")
    spans = {}
    for path in args.spans:
        with open(path) as f:
            spans.update(json.load(f))
    if not args.spans and {p.split(":")[0] for p in args.policies} & set(selection.GOLD):
        raise SystemExit("gold_* policies need --spans (python -m qkvsel.hotpot_spans)")
    paths = sorted({p for pat in args.data for p in glob.glob(pat)})
    if not paths:
        raise SystemExit(f"no data files match {args.data}")
    samples = []
    for p in paths:
        s = data.load_samples([p])
        s = s[: args.limit] if args.limit else s
        assign_decoys(s)
        samples += s
    samples = samples[args.shard:: args.num_shards]
    for x in samples:
        x["max_new_tokens"] = max(x.get("max_new_tokens", 32), args.min_new_tokens)
    for name in sorted({p.split(":")[0] for p in args.policies} & set(selection.GOLD)):
        have = {t for t in {x["task"] for x in samples} if any(name in spans.get(x["id"], {}) for x in samples
                                                               if x["task"] == t)}
        missing = sorted({x["task"] for x in samples if not x.get("mcq")} - have)
        if not have:  # a stale spans file would skip the policy silently
            raise SystemExit(f"{args.spans} has no {name} spans for {missing}: rerun python -m qkvsel.hotpot_spans")
        if missing:
            print(f"note: no {name} spans for {missing}, {name} policies run on {sorted(have)} only", flush=True)
    os.makedirs(os.path.join(args.out, "stats"), exist_ok=True)
    out_path = os.path.join(args.out, f"shard{args.shard}.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {json.loads(line)["id"] for line in f if '"policy": "full"' in line}
    print(f"{len(samples)} samples in shard {args.shard}/{args.num_shards}, {len(done)} already done", flush=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    runner = qmodel.load(args.model, args.device)
    selectors = {}
    for spec in args.selectors:
        name, path = spec.split("=", 1)
        selectors[name] = qselector.load(path, runner.device)
    for p in args.policies:
        o = selection.parse_policy(p)
        if o["name"].startswith("learned_"):
            name = o["name"][len("learned_"):]
            if name not in selectors:
                raise SystemExit(f"{p} needs --selectors {name}=<path>")
            if o["src"] is not None and max(selectors[name][1]) > o["src"]:
                raise SystemExit(f"{p}: selector {name} reads layers {selectors[name][1]}, not all <= {o['src']}")
    if selectors and args.window != 1:
        raise SystemExit("--selectors needs --window 1")
    scorers = {}
    for spec in args.scorers:
        name, sc = spec.split("=", 1)
        scorers[name] = qscorers.load(sc, runner.device)
    for p in args.policies:
        n = p.split(":")[0]
        if n.startswith("score_") and n[len("score_"):] not in scorers:
            raise SystemExit(f"{p} needs --scorers {n[len('score_'):]}=<spec>")
    if scorers and args.window != 1:
        raise SystemExit("--scorers needs --window 1")
    want_sent = any(selection.parse_policy(p)["sent"] for p in args.policies)
    if want_sent and args.window != 1:
        raise SystemExit(":sent policies need --window 1")
    if any(p.split(":")[0] == "layerwise" for p in args.policies) and args.window != 1:
        raise SystemExit("layerwise policies need --window 1")
    drafts = {}
    for spec in args.drafts:
        name, mid = spec.split("=", 1)
        drafts[name] = qmodel.load(mid, args.device)
        if drafts[name].tok.get_vocab() != runner.tok.get_vocab():
            raise SystemExit(f"draft {name} ({mid}) has another tokenizer: its token positions would not match")
    for p in args.policies:
        o = selection.parse_policy(p)
        if o["name"].startswith("draft_"):
            name = o["name"][len("draft_"):]
            if name not in drafts:
                raise SystemExit(f"{p} needs --drafts {name}=<model>")
            if o["src"] is not None and o["src"] not in drafts[name].attn_layers:
                raise SystemExit(f"{p}: draft {name} has attention layers {drafts[name].attn_layers}")
    for si, sample in enumerate(samples):
        if sample["id"] in done:
            continue
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        ctx_ids, q_ids = runner.encode(sample)
        draft_mass, draft_meta = draft_scores(drafts, sample, ctx_ids, q_ids, args.window)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()
        cache = runner.prefill(ctx_ids)
        snap = qmodel.snapshot(cache)
        CTL.start(len(ctx_ids), args.window)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_prefill = time.time() - t1
        meta = {"id": sample["id"], "bench": sample["bench"], "task": sample["task"],
                "target_length": sample["target_length"], "ctx_tokens": len(ctx_ids), "q_tokens": len(q_ids),
                "n_windows": CTL.n_windows, "window": args.window, "prefill_s": round(t_prefill, 2),
                **draft_meta}
        lines = []

        CTL.set_keep({})
        res = run_query(runner, cache, snap, sample, q_ids, record=True)[0]
        if not args.no_stats:
            save_stats(os.path.join(args.out, "stats", f"{sample['id']}.npz"), runner, len(q_ids))
        if args.save_mass:
            os.makedirs(os.path.join(args.out, "mass"), exist_ok=True)
            mass = torch.stack([CTL.stats[l]["mass"] if args.head_mass else CTL.stats[l]["mass"].sum(0)
                                for l in runner.attn_layers]).cpu().numpy()
            np.savez_compressed(os.path.join(args.out, "mass", f"{sample['id']}.npz"),
                                mass=mass.astype(np.float16 if args.head_mass else np.float32),
                                **{f"draft_{n}": np.stack([m.cpu().numpy() if args.head_mass else m.sum(0).cpu().numpy()
                                                           for m in dm.values()]).astype(np.float16 if args.head_mass
                                                                                         else np.float32)
                                   for n, dm in draft_mass.items()},
                                **{f"draft_{n}_layers": np.array(list(dm)) for n, dm in draft_mass.items()},
                                attn_layers=np.array(runner.attn_layers), window=args.window, ctx_len=len(ctx_ids),
                                q_len=len(q_ids))
        stats = CTL.stats
        inds = {}
        if sample["id"] in spans:  # evidence indicators per window, for the gold_* policies
            inds = span_indicators(runner, sample, ctx_ids, spans[sample["id"]])
            for name, ind in inds.items():
                stats[runner.attn_layers[0]][name] = selection._pool(ind.to(runner.device), args.window, 0.0).sum(-1)[None]
                meta[f"{name}_tokens"] = int(ind.sum())
        for name, dm in draft_mass.items():  # the draft's mass, each layer summed over heads and normalized
            norm = {l: (m.sum(0) / m.sum().clamp_min(1e-12))[None] for l, m in dm.items()}
            for l, m in norm.items():
                stats[runner.attn_layers[0]][f"draft_{name}@{l}"] = m
            stats[runner.attn_layers[0]][f"draft_{name}"] = sum(norm.values())
        if scorers or want_sent:
            q_ids_ctx, tgt_off = qscorers.target_offsets(runner.tok, sample["context"], qmodel.USER)
            assert q_ids_ctx == ctx_ids, "context tokenization differs"
        if want_sent:  # each context token's sentence, for the :sent / :sentm policies
            sid = selection.sentence_ids(sample["context"], tgt_off)
            stats[runner.attn_layers[0]]["sent"] = torch.from_numpy(sid).to(runner.device)
            meta["sentences"] = int(sid[-1]) + 1 if len(sid) else 0
        for name, sc in scorers.items():  # a text-reading scorer: per-token scores, mapped by character offsets
            t2 = time.time()
            s_tok = sc.score_tokens(sample, tgt_off)
            stats[runner.attn_layers[0]][f"score_{name}"] = torch.from_numpy(s_tok)[None].to(runner.device)
            meta[f"score_{name}_s"] = round(time.time() - t2, 2)
        for name, (net, layers) in selectors.items():  # learned scores from this run's per-head mass (window 1)
            stats[runner.attn_layers[0]][f"learned_{name}"] = qselector.score(
                net, [stats[l]["mass"] for l in layers], len(ctx_ids), len(q_ids))[None]
        # Teacher-force the full run's own answer when it is right: the model's formatting (e.g. **bold**) is part of
        # it, so the log-prob drop under selection is not hidden by a format mismatch. Otherwise the plain gold answer.
        ref = None
        if not sample.get("mcq") and not args.no_gold:
            meta["gold_ref"] = "full_pred" if res["score"] == 1 else "gold"
            ref = res["pred"] if res["score"] == 1 else data.gold_text(sample)
            res["gold_logprob"] = gold_logprob(runner, cache, snap, q_ids, ref)[0]
        decoy = sample.get("decoy")
        if decoy:
            meta["decoy"] = decoy
            meta["decoy_in_ctx"] = float(np.mean([data.normalize(a) in data.normalize(sample["context"]) for a in decoy]))
        lines.append({**meta, "policy": "full", "budget": None, "attended": 1.0, **res})

        if need and ref is not None:
            t1 = time.time()
            grads, done = {}, {}
            for name in sorted(need):
                if name.endswith("_decoy"):
                    if not decoy:
                        continue
                    text = data.gold_text({**sample, "answers": decoy})
                elif name == "contrib_ig_self":
                    if not data.normalize(res["pred"]):
                        continue  # empty answer: nothing to attribute
                    text = res["pred"]
                else:
                    text = ref
                steps = args.ig_steps if name.startswith("contrib_ig") else 0
                if (text, steps) not in done:  # contrib_ig_self = contrib_ig when full is right (same target)
                    done[text, steps] = contrib_grads(runner, cache, snap, q_ids,
                                                      runner.tok(text, add_special_tokens=False).input_ids, steps)
                grads[name] = done[text, steps]
                for i, l in enumerate(runner.attn_layers):
                    stats[l][name] = selection._pool(grads[name][i], args.window, 0.0).sum(-1)[None]  # [1, nW]
            meta["contrib_s"] = round(time.time() - t1, 1)
            if args.save_contrib:
                os.makedirs(os.path.join(args.out, "contrib"), exist_ok=True)
                np.savez_compressed(os.path.join(args.out, "contrib", f"{sample['id']}.npz"),
                                    **{("grad" if k == "contrib" else k): (g.sum(0).half() if args.contrib_sum else g)
                                       .cpu().numpy() for k, g in grads.items()},
                                    attn_layers=np.array(runner.attn_layers), ctx_len=len(ctx_ids), q_len=len(q_ids),
                                    ref=meta["gold_ref"], full_right=res["score"] == 1,
                                    **{f"span_{k}": v.numpy().astype(np.uint8) for k, v in inds.items()})
            lines[-1].update(contrib_s=meta["contrib_s"])

        jobs = []
        for budget in [] if args.record_only else args.budgets:
            if budget // args.window >= CTL.n_windows:
                continue
            for policy in args.policies:
                name = policy.split(":")[0]
                if budget <= 0 and selection.parse_policy(policy)["cp"] is None and selection.parse_policy(policy)["th"] is None:
                    continue  # no cap: only an adaptive cutoff knows when to stop
                if (name in selection.CONTRIB + selection.GOLD or name.startswith(("learned_", "draft_", "score_"))) \
                        and name not in stats[runner.attn_layers[0]]:
                    continue  # multiple choice, no gold answer or no decoy: no gradient; no spans for this sample
                if name == "layerwise":  # selected during the query pass
                    jobs.append((policy, budget, {}, selection.layerwise_config(policy, budget, args.sink,
                                                                                 args.recent)))
                    continue
                jobs.append((policy, budget, selection.build_keep(
                    policy, stats, runner.attn_layers, runner.n_kv, budget, args.window, args.sink, args.recent,
                    seed=si, device=runner.device), None))
        compress = []  # (policy, budget, kept token indices) for --compress
        for j in range(0, len(jobs), args.batch):
            chunk = jobs[j: j + args.batch]
            CTL.set_keep([keep for _, _, keep, _ in chunk])
            CTL.set_dyn([dyn for _, _, _, dyn in chunk])
            results = run_query(runner, cache, snap, sample, q_ids, len(chunk), ref=ref)
            for i, ((policy, budget, keep, dyn), res) in enumerate(zip(chunk, results)):
                if dyn is not None:  # the keep sets the query pass chose, per layer
                    keep = {l: torch.isfinite(CTL.keep[l][i]) for l in runner.attn_layers}
                att = selection.attended_fraction(keep, runner.attn_layers, CTL.n_windows, args.window, CTL.ctx_len)
                lines.append({**meta, "policy": policy, "budget": budget, "attended": att, **res})
                last = keep.get(runner.attn_layers[-1])
                if args.compress and last is not None:
                    tok = last.any(0).repeat_interleave(args.window)[: CTL.ctx_len]
                    compress.append((policy, budget, torch.nonzero(tok)[:, 0].tolist()))
        CTL.set_keep({})
        del cache, snap  # the compressed runs replace the context in CTL
        for policy, budget, idx in compress:
            for mode in args.compress:
                res = compressed_run(runner, sample, ctx_ids, q_ids, idx, mode, ref)
                lines.append({**meta, "policy": f"{policy}@{mode}", "budget": budget,
                              "attended": len(idx) / len(ctx_ids), **res})
        if decoy:  # how often each policy says the wrong answer (full included): the baseline for contrib_decoy
            for line in lines:
                line["decoy_hit"] = data.score({**sample, "answers": decoy}, line["pred"])
        full_line = lines[0]  # (res is reused by the policy loop above)
        if not sample.get("mcq") and data.normalize(full_line["pred"]):
            # does this policy reproduce full attention's answer: on contrib_ig_self, whether the evidence for that
            # answer supports it (the label-free check); full_right says whether it was the right answer
            for line in lines:
                line["self_hit"] = data.score({**sample, "answers": [full_line["pred"].strip()]}, line["pred"])
                line["full_right"] = full_line["score"] == 1
        CTL.set_keep({})
        CTL.ctx_kv = {}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # the "full" line goes last so a sample only counts as done once all its lines are written
        lines = lines[1:] + lines[:1]
        with open(out_path, "a") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")
        full = lines[-1]
        mem = f" peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB" if torch.cuda.is_available() else ""
        print(f"[{si + 1}/{len(samples)}] {sample['id']} ctx={len(ctx_ids)} full score={full['score']:.2f} "
              f"prefill {t_prefill:.1f}s total {time.time() - t0:.1f}s{mem}", flush=True)


if __name__ == "__main__":
    main()
