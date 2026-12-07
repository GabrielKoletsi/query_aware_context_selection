"""Train a learned selector (qkvsel.selector) on one target, from an oracle record run, and report held-out recall.

    python -m qkvsel.train_selector results/oracle/run18 --target gold_ig --out results/selectors/gold_ig.pt

The run must have been made with --window 1 --save_mass --head_mass --save_contrib --spans and the contrib_ig and
contrib_ig_self policies (README, run18): per sample, <run>/mass/<id>.npz (per-head mass, the inputs) and
<run>/contrib/<id>.npz (the IG targets and the supporting-fact indicator). Targets, each made a distribution over the
context tokens (the loss is the cross-entropy between it and the softmax of the scores, a listwise ranking loss):
    gold_ig      positive part of contrib_ig summed over the 8 layers (IG toward the gold answer, or full's own answer
                 when full is right)
    gold_ig_abs  |contrib_ig summed over layers|
    self_ig      positive part of contrib_ig_self (IG toward full attention's own answer, right or wrong: no label)
    self_ig_abs  |contrib_ig_self summed over layers|
    gold_sp      HotpotQA's supporting-fact tokens, uniform
    attn         the attention mass of the layers the selector does not read (all 8 if it reads all of them)
1 sample in 10 (by id) is held out. Per epoch it prints, on the held-out samples, the loss, the recall of the target
in the top-k tokens, and the recall of the supporting-fact tokens in the top-k, against the plain attention mass of
the input layers (Gaussian sigma 16, as from_layer:19:g16) as a baseline. --n_train caps the training samples, for
learning curves. The test that matters is the GPU run of the learned_<name> policy on unseen questions (run19).
"""
import argparse
import glob
import math
import os
import random
import zlib

import numpy as np
import torch

from qkvsel import selection, selector

TARGETS = ("gold_ig", "gold_ig_abs", "self_ig", "self_ig_abs", "gold_sp", "attn")


def target(name, mass, layers, attn_layers, contrib):
    """Distribution over the context tokens (float32 [T]) or None when the sample has no such target."""
    if name.startswith(("gold_ig", "self_ig")):
        key = "contrib_ig" if name.startswith("gold_ig") else "contrib_ig_self"
        if key not in contrib:
            return None
        t = contrib[key].astype(np.float32)
        t = t.sum(0) if t.ndim == 2 else t  # per layer, or already summed (oracle.py --contrib_sum)
        t = np.abs(t) if name.endswith("_abs") else np.maximum(t, 0)
    elif name == "gold_sp":
        if "span_gold_sp" not in contrib:
            return None
        t = contrib["span_gold_sp"].astype(np.float32)
    elif name == "attn":
        rest = [i for i, l in enumerate(attn_layers) if l not in layers] or list(range(len(attn_layers)))
        t = mass[rest].astype(np.float32).sum((0, 1))
    else:
        raise ValueError(name)
    t = t.astype(np.float32)
    s = t.sum()
    return t / s if s > 0 else None


def load_run(run, layers, name, limit=None):
    out = []
    for path in sorted(glob.glob(os.path.join(run, "mass", "*.npz"))):
        sid = os.path.basename(path)[:-4]
        cpath = os.path.join(run, "contrib", f"{sid}.npz")
        if not os.path.exists(cpath):
            continue
        z, c = np.load(path), dict(np.load(cpath))
        attn_layers = [int(x) for x in z["attn_layers"]]
        layers = attn_layers if layers is None else layers
        mass = z["mass"]
        assert mass.ndim == 3, f"{path}: per-head mass needed (oracle.py --head_mass)"
        t = target(name, mass, layers, attn_layers, c)
        if t is None:
            continue
        x = mass[[attn_layers.index(l) for l in layers]]  # [n_layers, heads, T] float16
        sp = c.get("span_gold_sp")
        out.append(dict(id=sid, layers=layers, x=x, ctx_len=int(z["ctx_len"]), q_len=int(z["q_len"]), t=t,
                        sp=None if sp is None else sp.astype(bool)))
        if limit and len(out) >= limit:
            break
    return out


def held_out(sid, every=10):
    return zlib.crc32(sid.encode()) % every == 0


def recall(scores, t, sp, ks):
    """{k: (target mass in the top-k tokens, fraction of supporting-fact tokens in the top-k)}."""
    out = {}
    order = torch.argsort(scores, descending=True)
    for k in ks:
        top = order[:k]
        r_sp = float(sp[top].sum() / max(1, sp.sum())) if sp is not None and sp.any() else math.nan
        out[k] = (float(t[top].sum()), r_sp)
    return out


def evaluate(net, data, ks, device):
    net.eval()
    loss, rec, base = [], {k: [] for k in ks}, {k: [] for k in ks}
    with torch.no_grad():
        for s in data:
            x = selector.features(torch.from_numpy(s["x"]), s["ctx_len"], s["q_len"]).to(device)
            t = torch.from_numpy(s["t"]).to(device)
            pred = net(x[None])[0].float()
            loss.append(float(-(t * torch.log_softmax(pred, -1)).sum()))
            sp = None if s["sp"] is None else torch.from_numpy(s["sp"]).to(device)
            for k, v in recall(pred, t, sp, ks).items():
                rec[k].append(v)
            attn = selection.gaussian(torch.from_numpy(s["x"]).to(device).float().sum((0, 1))[None], 16)[0]
            for k, v in recall(attn, t, sp, ks).items():
                base[k].append(v)
    net.train()
    m = lambda xs, i: float(np.nanmean([x[i] for x in xs])) if xs else math.nan  # noqa: E731
    return float(np.mean(loss)), {k: (m(rec[k], 0), m(rec[k], 1)) for k in ks}, {k: (m(base[k], 0), m(base[k], 1))
                                                                                  for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="oracle record run with mass/ and contrib/")
    ap.add_argument("--target", required=True, choices=TARGETS)
    ap.add_argument("--layers", type=int, nargs="+", default=None,
                    help="attention layers whose mass the selector reads (default all: learned_<name> in all layers; "
                         "only layers <= L: learned_<name>:L)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, default=None, help="cap on training samples (learning curve)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--ks", type=int, nargs="+", default=[1024, 4096])
    ap.add_argument("--holdout", type=int, default=10, help="hold out 1 sample in this many (by id hash)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    data = load_run(args.run, args.layers, args.target)
    val = [s for s in data if held_out(s["id"], args.holdout)]
    train = [s for s in data if not held_out(s["id"], args.holdout)]
    rng.shuffle(train)
    train = train[: args.n_train] if args.n_train else train
    if not train or not val:
        raise SystemExit(f"{len(train)} training and {len(val)} held-out samples with target {args.target}")
    args.layers = data[0]["layers"]
    n_in = len(args.layers) * data[0]["x"].shape[1]
    print(f"target {args.target}: {len(train)} training, {len(val)} held-out samples; {n_in} input channels "
          f"(layers {args.layers})", flush=True)
    net = selector.Selector(n_in, width=args.width).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(train)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))

    def report(epoch, best):
        loss, rec, base = evaluate(net, val, args.ks, args.device)
        cells = "  ".join(f"top{k}: target {r[0]:.3f} (attn {b[0]:.3f}) sp {r[1]:.3f} (attn {b[1]:.3f})"
                          for (k, r), b in zip(rec.items(), base.values()))
        print(f"epoch {epoch}: held-out loss {loss:.4f}  {cells}", flush=True)
        if loss < best:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            selector.save(args.out, net, args.layers, args.target,
                          {"epoch": epoch, "val_loss": loss, "n_train": len(train), "recall": rec, "attn_recall": base})
        return min(loss, best)

    best = report(0, math.inf)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train)
        run_loss = []
        for s in train:
            x = selector.features(torch.from_numpy(s["x"]), s["ctx_len"], s["q_len"]).to(args.device)
            t = torch.from_numpy(s["t"]).to(args.device)
            loss = -(t * torch.log_softmax(net(x[None])[0].float(), -1)).sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss.append(loss.item())
        print(f"epoch {epoch}: train loss {np.mean(run_loss):.4f}", flush=True)
        best = report(epoch, best)
    print(f"saved the best held-out epoch to {args.out}")


if __name__ == "__main__":
    main()
