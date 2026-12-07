"""Summaries of an oracle run (CPU; copy results/oracle/<run> back and run it locally).

    python -m qkvsel.analyze results/oracle/run1 [--window 64] [--budget 4096]

1. Attention-mass recall, from the stats of the full runs. For a selection made from source S at budget k:
   the fraction of layer T's context attention (summed over heads and query tokens) that lands in the kept windows.
   Sources: each layer with each aggregation (mass, max, mean logits, mass of the last prompt token only), per-KV-head
   selection, the all-layer sum, random and recent windows.
   -> recall.csv; recall_heatmap_<bench>_<len>.png (source x target layer at --budget);
      recall_budget_<bench>.png (recall averaged over the layers after the source, vs budget)
2. Task results, from the shard jsonl files: mean score, gold log-prob and attended fraction per policy and budget.
   -> scores.csv; scores_<bench>.png
--window coarsens the stats (a multiple of the window the run used), so window size can be studied offline.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from qkvsel import selection

LENGTH_BINS = [32768, 65536, 131072, 262144]


def length_bin(n):
    return next((b for b in LENGTH_BINS if n <= b), LENGTH_BINS[-1])


def load_stats(path, window):
    """Stats of one sample as {layer: {key: [heads, n_windows]}}, coarsened to `window` tokens per window."""
    z = np.load(path)
    f = window // int(z["window"])
    assert f >= 1 and window % int(z["window"]) == 0, "--window must be a multiple of the run's window"
    keys = [k for k in z.files if k in ("mass", "mass_last", "max", "mean") or k.startswith("mass_t")]
    layers = z["attn_layers"].tolist()
    arr = {k: torch.from_numpy(z[k]) for k in keys}
    stats = {l: {k: arr[k][i] for k in keys} | {"rows": 1} for i, l in enumerate(layers)}
    return selection.coarsen(stats, f), layers, int(z["ctx_len"])


def sources(layers, stats):
    temps = sorted((k[len("mass_"):] for k in stats[layers[0]] if k.startswith("mass_t")), key=lambda t: float(t[1:]))
    s = [f"L{l}:{agg}" for l in layers for agg in ("mass", "max", "mean", "mass_last", "gmean", *temps)]
    s += [f"L{l}:mass:ph" for l in layers]
    return s + ["sum", "random", "recent"]


def keep_for(src, stats, layers, n_kv, nw, k, sink, recent, seed):
    if src.startswith("L"):
        l, *rest = src[1:].split(":")
        agg = rest[0]
        ph = "ph" in rest
        return selection.topk_keep(selection.window_scores(stats, int(l), agg, ph, n_kv), k, sink, recent)
    policy = {"sum": "oracle_sum", "random": "random", "recent": "recent"}[src]
    keep = selection.build_keep(policy, stats, layers, n_kv, k, 1, sink, recent, seed=seed)
    return keep[layers[0]]


def recall_table(run, window, budgets, sink, recent, n_kv):
    meta = {}
    for p in glob.glob(os.path.join(run, "shard*.jsonl")):
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if r["policy"] == "full":
                    meta[r["id"]] = r
    rows = []
    for i, p in enumerate(sorted(glob.glob(os.path.join(run, "stats", "*.npz")))):
        sid = os.path.basename(p)[:-4]
        m = meta.get(sid)
        if m is None:
            continue
        stats, layers, ctx_len = load_stats(p, window)
        nw = stats[layers[0]]["mass"].shape[-1]
        h = stats[layers[0]]["mass"].shape[0]
        for budget in budgets:
            k = budget // window
            if k >= nw:
                continue
            for src in sources(layers, stats):
                kw = keep_for(src, stats, layers, n_kv, nw, k, sink, recent, seed=i)
                kw = kw.repeat_interleave(h // kw.shape[0], dim=0) if kw.shape[0] > 1 else kw
                for t in layers:
                    mass = stats[t]["mass"]
                    rec = (mass * kw).sum().item() / max(mass.sum().item(), 1e-12)
                    rows.append({"id": sid, "bench": m["bench"], "task": m["task"],
                                 "length": length_bin(m["ctx_tokens"]), "budget": budget, "source": src,
                                 "target": t, "recall": rec})
    return pd.DataFrame(rows)


def plot_recall(df, out, budget):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for (bench, length), d in df[df.budget == budget].groupby(["bench", "length"]):
        srcs = [s for s in d.source.unique() if s.endswith(":mass") or s in ("sum", "random", "recent")]
        piv = d[d.source.isin(srcs)].pivot_table(index="source", columns="target", values="recall").reindex(srcs)
        fig, ax = plt.subplots(figsize=(7, 0.4 * len(srcs) + 1.5))
        im = ax.imshow(piv.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(piv.columns)), [f"L{c}" for c in piv.columns])
        ax.set_yticks(range(len(srcs)), srcs)
        for (yi, xi), v in np.ndenumerate(piv.values):
            ax.text(xi, yi, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w" if v < 0.6 else "k")
        ax.set_xlabel("target layer (attention mass captured)")
        ax.set_title(f"{bench}, {length // 1024}k, budget {budget} tokens")
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"recall_heatmap_{bench}_{length // 1024}k.png"), dpi=130)
        plt.close(fig)

    # realizable from_layer view: recall over the layers after the source, vs budget
    d = df[df.source.str.startswith("L")].copy()
    d["src_layer"] = d.source.str.split(":").str[0].str[1:].astype(int)
    d = d[d.target > d.src_layer]
    for bench, db in d.groupby("bench"):
        g = db.groupby(["source", "budget"]).recall.mean().unstack(0)
        mass_srcs = [c for c in g.columns if c.endswith(":mass")]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        g[mass_srcs].plot(ax=axes[0], marker="o", logx=True)
        axes[0].set_title(f"{bench}: recall of later layers' mass (mass aggregation)")
        first = sorted({s.split(":")[0] for s in g.columns}, key=lambda s: int(s[1:]))[0]
        g[[c for c in g.columns if c.startswith(first + ":")]].plot(ax=axes[1], marker="o", logx=True)
        axes[1].set_title(f"{bench}: aggregation comparison, source {first}")
        for ax in axes:
            ax.set_xlabel("budget (tokens)")
            ax.set_ylabel("recall")
            ax.set_ylim(0, 1)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"recall_budget_{bench}.png"), dpi=130)
        plt.close(fig)


def score_table(run):
    rows = []
    for p in glob.glob(os.path.join(run, "shard*.jsonl")):
        with open(p) as f:
            rows += [json.loads(line) for line in f]
    if not rows:
        raise SystemExit(f"no results in {run}/shard*.jsonl: the oracle jobs wrote nothing (check their logs)")
    df = pd.DataFrame(rows)
    df["length"] = df.ctx_tokens.map(length_bin)
    df["budget"] = df.budget.fillna(0).astype(int)
    return df


def plot_scores(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for bench, db in df.groupby("bench"):
        lengths = sorted(db.length.unique())
        fig, axes = plt.subplots(1, len(lengths), figsize=(5 * len(lengths), 4), squeeze=False)
        for ax, length in zip(axes[0], lengths):
            d = db[db.length == length]
            full = d[d.policy == "full"].score.mean()
            g = d[d.policy != "full"].groupby(["budget", "policy"]).score.mean().unstack(1)
            g.plot(ax=ax, marker="o", logx=True, legend=ax is axes[0][-1])
            ax.axhline(full, color="k", ls="--", label="full")
            ax.set_title(f"{bench}, {length // 1024}k (n={d.id.nunique()})")
            ax.set_xlabel("budget (tokens)")
            ax.set_ylabel("score")
        if ax.get_legend():
            ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"scores_{bench}.png"), dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--window", type=int, default=None, help="analysis window (default: the run's)")
    ap.add_argument("--budgets", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--budget", type=int, default=4096, help="budget shown in the heatmaps")
    ap.add_argument("--n_kv", type=int, default=4)
    ap.add_argument("--no_recall", action="store_true")
    args = ap.parse_args()
    with open(os.path.join(args.run, "args.json")) as f:
        run_args = json.load(f)
    window = args.window or run_args["window"]
    out = os.path.join(args.run, "analysis")
    os.makedirs(out, exist_ok=True)

    sc = score_table(args.run)
    agg = sc.groupby(["bench", "task", "length", "policy", "budget"]).agg(
        n=("id", "nunique"), score=("score", "mean"), gold_logprob=("gold_logprob", "mean"),
        attended=("attended", "mean")).reset_index()
    agg.to_csv(os.path.join(out, "scores.csv"), index=False)
    overall = sc.groupby(["bench", "length", "policy", "budget"]).score.mean().unstack(["budget"])
    print(overall.round(3).to_string())
    plot_scores(sc, out)

    if not args.no_recall:
        rc = recall_table(args.run, window, args.budgets, run_args["sink"], run_args["recent"], args.n_kv)
        rc.to_csv(os.path.join(out, "recall.csv"), index=False)
        b = args.budget if args.budget in rc.budget.values else rc.budget.max()
        print(rc[rc.budget == b].groupby(["bench", "length", "source"]).recall.mean().unstack(["bench", "length"])
              .round(3).to_string())
        plot_recall(rc, out, b)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
