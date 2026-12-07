"""Paired comparison of policies against a reference policy, with bootstrap confidence intervals.

    python -m qkvsel.paired results/oracle/run5 [more runs ...] --ref from_layer:7:g16
    python -m qkvsel.paired results/oracle/run7 --ref full     (every policy minus full attention, same samples)
    python -m qkvsel.paired results/oracle/run8 --ref full --metric f1   (token F1; recomputed from the data files
                                                                          for runs that did not record it)

Every policy is compared with --ref on the same samples (same task, length, budget): the per-sample score differences
are averaged and resampled (bootstrap over samples) for a 95% interval. Pairing removes the sample-to-sample variance
that dominates the plain means (a 0/1 score over 200 samples has a standard error of ~3.5 points; the paired
difference of two similar policies is far tighter). Several runs can be given: their lines are pooled, the later run
winning on a repeated (sample, policy, budget).

Prints, per task: mean difference to the reference in points, with the interval, '*' when it excludes 0. Writes
<first run>/analysis/paired_<ref>.csv.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from qkvsel.analyze import length_bin
from qkvsel import data
from qkvsel.compare import load


def add_f1(df, patterns):
    """Fill in token F1 from each line's prediction and its sample's gold answers (read from the data files)."""
    if "f1" in df and df.f1.notna().all():
        return df
    answers = {}
    for p in sorted({p for pat in patterns for p in glob.glob(pat)}):
        with open(p) as f:
            for line in f:
                s = json.loads(line)
                if not s.get("mcq"):
                    answers[s["id"]] = s["answers"]
    missing = set(df.id) - set(answers)
    if missing:
        raise SystemExit(f"{len(missing)} sample ids not in --data {patterns} (e.g. {sorted(missing)[:3]})")
    f1 = [data.f1({"answers": answers[i]}, p) for i, p in zip(df.id, df.pred)]
    return df.assign(f1=df.f1.fillna(pd.Series(f1, index=df.index)) if "f1" in df else f1)


def rescore(df, tasks, patterns):
    """The score of the lines of `tasks` recomputed from their prediction (a run made before a scoring change)."""
    hit = df.task.str.startswith(tuple(tasks))
    samples = {}
    for p in sorted({p for pat in patterns for p in glob.glob(pat)}):
        with open(p) as f:
            for line in f:
                s = json.loads(line)
                if s["task"].startswith(tuple(tasks)):
                    samples[s["id"]] = s
    missing = set(df.id[hit]) - set(samples)
    if missing:
        raise SystemExit(f"{len(missing)} sample ids not in --data {patterns} (e.g. {sorted(missing)[:3]})")
    new = [data.score(samples[i], p) for i, p in zip(df.id[hit], df.pred[hit])]
    changed = int((df.loc[hit, "score"].to_numpy() != np.array(new)).sum())
    print(f"rescored {int(hit.sum())} lines of {tasks}: {changed} changed")
    df = df.copy()
    df.loc[hit, "score"] = new
    return df


def boot_ci(d, n_boot, rng):
    if len(d) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(1)
    return np.quantile(m, 0.025), np.quantile(m, 0.975)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref", required=True, help="reference policy, e.g. from_layer:7:g16")
    ap.add_argument("--metric", default="score", choices=["score", "f1", "gold_logprob", "decoy_hit", "self_hit"])
    ap.add_argument("--data", nargs="+", default=["data/*.jsonl", "data/big/*.jsonl"],
                    help="data files with the gold answers, for --metric f1 on runs that did not record it")
    ap.add_argument("--rescore", nargs="+", default=[], metavar="TASK",
                    help="recompute the score of these tasks (prefix match, e.g. st_track) from each line's prediction "
                         "with the current data.score, reading the samples from --data")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    df = pd.concat([load(r) for r in args.runs]).drop_duplicates(["id", "policy", "budget"], keep="last")
    df["length"] = df.ctx_tokens.map(length_bin)
    if args.rescore:
        df = rescore(df, args.rescore, args.data)
    if args.metric == "f1":
        # single-answer QA only: list answers (vartrack, multivalue) are scored by the fraction found, F1 is meaningless
        df = add_f1(df[df.task.str.startswith("qa_")], args.data)
    if args.ref not in set(df.policy):
        raise SystemExit(f"reference {args.ref!r} not in the runs; policies: {sorted(set(df.policy))}")
    rng = np.random.default_rng(0)
    rows = []
    full = df[df.policy == "full"].set_index("id")[args.metric]
    for (task, length, budget), g in df[df.policy != "full"].groupby(["task", "length", "budget"]):
        # --ref full: every budget is compared with the same sample's full-attention run
        ref = full[full.index.isin(g.id)] if args.ref == "full" else g[g.policy == args.ref].set_index("id")[args.metric]
        for pol, gp in g.groupby("policy"):
            x = gp.set_index("id")[args.metric]
            ids = x.index.intersection(ref.index)
            d = (x[ids] - ref[ids]).to_numpy(dtype=float)
            lo, hi = boot_ci(d, args.n_boot, rng)
            rows.append(dict(task=task, length=length, budget=budget, policy=pol, n=len(ids), mean=x[ids].mean(),
                             diff=d.mean() if len(d) else np.nan, lo=lo, hi=hi,
                             wins=int((d > 0).sum()), losses=int((d < 0).sum())))
    res = pd.DataFrame(rows)
    out = os.path.join(args.runs[0], "analysis")
    os.makedirs(out, exist_ok=True)
    res.to_csv(os.path.join(out, f"paired_{args.ref.replace(':', '_')}.csv"), index=False)

    scale = 1 if args.metric == "gold_logprob" else 100
    unit = "nats" if args.metric == "gold_logprob" else "points"
    pd.set_option("display.width", 250)
    for task, t in res.groupby("task"):
        f = df[(df.policy == "full") & (df.task == task)].groupby("length")[args.metric].mean()
        r = t[t.policy == args.ref].set_index(["length", "budget"])["mean"] if args.ref != "full" else f
        print(f"\n== {task}: {args.metric} minus {args.ref}, in {unit} [95% CI], n={t.n.max()} per cell ==")
        print("full:", (f * scale).round(1).to_dict(), "  ref:", (r * scale).round(1).to_dict())

        def cell(x):
            sig = "*" if x.lo > 0 or x.hi < 0 else " "
            return f"{x['diff'] * scale:+6.1f} [{x.lo * scale:+5.1f},{x.hi * scale:+5.1f}]{sig}"
        t = t[t.policy != args.ref].assign(cell=lambda x: x.apply(cell, axis=1))
        print(t.pivot_table(index="policy", columns=["length", "budget"], values="cell", aggfunc="first").to_string())
    print(f"\nwrote {os.path.join(out, 'paired_' + args.ref.replace(':', '_') + '.csv')}")


if __name__ == "__main__":
    main()
