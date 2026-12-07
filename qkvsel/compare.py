"""Compare two oracle runs line by line, e.g. a batched rerun against the sequential run it should reproduce.

    python -m qkvsel.compare results/oracle/run4 results/oracle/run4_check

Joins the lines on (sample, policy, budget) and reports, overall and per policy:
  pred_same     fraction of identical predictions (greedy decode)
  score_same    fraction of identical scores
  dlogprob      mean and max |difference| of the teacher-forced gold log-prob
  score a / b   mean score in each run, over the shared lines
Batching changes only floating-point summation order, so expect pred_same ~1 with the few differences in near-ties of
the greedy decode, dlogprob ~1e-3 (bf16), and per-policy mean scores equal within noise.
"""
import argparse
import glob
import json
import os

import pandas as pd


def load(run):
    rows = []
    for p in sorted(glob.glob(os.path.join(run, "shard*.jsonl"))):
        with open(p) as f:
            rows += [json.loads(line) for line in f]
    if not rows:
        raise SystemExit(f"no results in {run}")
    df = pd.DataFrame(rows)
    df["budget"] = df["budget"].fillna(0).astype(int)
    return df.drop_duplicates(["id", "policy", "budget"], keep="last")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--show", type=int, default=5, help="differing predictions to print")
    args = ap.parse_args()
    a, b = load(args.a), load(args.b)
    key = ["id", "policy", "budget"]
    cols = ["pred", "score"] + (["gold_logprob"] if "gold_logprob" in a and "gold_logprob" in b else [])
    m = a[key + ["task", "ctx_tokens"] + cols].merge(b[key + cols], on=key, suffixes=("_a", "_b"))
    print(f"{len(a)} lines in a, {len(b)} in b, {len(m)} shared ({m.id.nunique()} samples)")
    if m.empty:
        raise SystemExit("nothing to compare")
    m["pred_same"] = m.pred_a == m.pred_b
    m["score_same"] = m.score_a == m.score_b
    agg = dict(n=("pred_same", "size"), pred_same=("pred_same", "mean"), score_same=("score_same", "mean"),
               score_a=("score_a", "mean"), score_b=("score_b", "mean"))
    if "gold_logprob" in cols:
        m["dlp"] = (m.gold_logprob_a - m.gold_logprob_b).abs()
        agg.update(dlogprob_mean=("dlp", "mean"), dlogprob_max=("dlp", "max"))
    pd.set_option("display.width", 200)
    print("\n== overall ==")
    print(m.assign(all="all").groupby("all").agg(**agg).round(4).to_string())
    print("\n== per policy (budget 0 = full) ==")
    print(m.groupby(["policy", "budget"]).agg(**agg).round(4).to_string())
    print("\n== per task ==")
    print(m.groupby("task").agg(**agg).round(4).to_string())
    diff = m[~m.pred_same]
    if len(diff):
        print(f"\n{len(diff)} differing predictions, first {min(args.show, len(diff))}:")
        for _, r in diff.head(args.show).iterrows():
            print(f"  {r.id} {r.policy} {r.budget}: {r.pred_a!r} (score {r.score_a}) vs {r.pred_b!r} (score {r.score_b})")


if __name__ == "__main__":
    main()
