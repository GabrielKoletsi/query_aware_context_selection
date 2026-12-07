"""Why a trained selector does (not) help: run only the selector (no 4B model) on an evaluation set and measure what
its sentence selection keeps of the known evidence, at the oracle's budgets, in 4B tokens.

    python -m qkvsel.selcheck --data "data/big/ruler_qa_hotpot_*.jsonl" --spans data/big/spans.json \
        --scorers mb=enc:results/encoders/modernbert --budgets 256 512 1024 4096 \
        --run results/oracle/run27 --leak results/leak_big.json

Per scorer, task@length and budget (selection as the oracle's score_<name>:sent:s<sink>):
    sp      share of the evidence tokens (gold_sp) kept
    all     samples with every evidence sentence kept
    para    share of the gold-paragraph tokens kept
    prec    share of the kept tokens that are in the gold paragraphs (the rest are distractors)
with --cp, the same for adaptive budgets (the oracle's :cp<x>) plus the tokens they keep; and over all sentences
ranked by the selector, the tokens needed to cover all the evidence (median / 90th percentile,
and the context length). With --run (an oracle run that has policy score_<name>:sent:s<sink>@renum): its score minus
full's, split by whether the selection kept all the evidence; a selector that misses evidence loses on the samples
it missed, one that keeps it but still does not gain is held back by what else it keeps. With --leak (leakcheck
--out): every policy of --run minus full, on samples whose evidence was never training evidence vs the others.
"""
import argparse
import glob
import json
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoTokenizer

from qkvsel import data, model as qmodel, scorers, selection


def indicator(off, spans):
    ind = np.zeros(len(off), dtype=bool)
    for b, e in spans:
        ind[(off[:, 1] > b) & (off[:, 0] < e)] = True
    return ind


def cover_tokens(scores, sid, sp):
    """Tokens of the best-ranked sentences (summed score) needed until every evidence sentence is in."""
    nsent = int(sid[-1]) + 1
    tot = np.bincount(sid, weights=scores, minlength=nsent)
    length = np.bincount(sid, minlength=nsent)
    need = set(np.unique(sid[sp]).tolist())
    used = 0
    for j in np.argsort(-tot):
        used += length[j]
        need.discard(int(j))
        if not need:
            return used
    return used


def load_lines(run):
    lines = [json.loads(x) for p in sorted(glob.glob(f"{run}/shard*.jsonl")) for x in open(p)]
    full = {(x["id"]): x["score"] for x in lines if x["policy"] == "full"}
    return lines, full


def show(s, off, sid, keep, sp, t, key):
    """The kept sentences (*: holds evidence) and the evidence sentences left out (-), each with its share of the
    selector's mass in log10 relative to the top sentence (0 = the top sentence, -2 = a hundredth of it)."""
    ctx = s["context"]
    tot = np.bincount(sid, weights=t)
    top = np.log10(max(tot.max(), 1e-30))  # sentence mass in log10 relative to the top sentence
    print(f"\n-- {key} {s['id']}: kept {int(keep.sum())} tokens; question: {scorers.question_text(s)[:150]!r}")
    for i in np.unique(sid):
        m = sid == i
        k, e = bool(keep[m].any()), bool(sp[m].any())
        if not (k or e):
            continue
        idx = np.nonzero(m)[0]
        text = ctx[max(off[idx[0], 0], 0): off[idx[-1], 1]].strip().replace("\n", " ")
        mark = ("*" if e else " ") if k else "-"
        print(f"  {mark} {np.log10(max(t[m].sum(), 1e-30)) - top:7.2f} {text[:150]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--spans", nargs="+", required=True, help="spans.json files (merged)")
    ap.add_argument("--scorers", nargs="+", default=[], help="name=spec (qkvsel.scorers.load)")
    ap.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024, 4096])
    ap.add_argument("--cp", type=float, nargs="*", default=[],
                    help="adaptive budgets (the oracle's :cp<x>): sentences until they hold x of the selector's mass, "
                         "capped at the largest budget")
    ap.add_argument("--th", type=float, nargs="*", default=[],
                    help="the oracle's :th<p> (selectors trained with --bce_weight; meaningless for others): sentences "
                         "with sigmoid(u) >= p, capped as cp")
    ap.add_argument("--cp_cap", type=int, default=None,
                    help="the cp levels' token cap (default: the largest --budgets; 0 = no cap)")
    ap.add_argument("--sink", type=int, default=4)
    ap.add_argument("--limit", type=int, default=200, help="samples per data file")
    ap.add_argument("--run", default=None, help="oracle run to split by kept-all-evidence (and by --leak)")
    ap.add_argument("--leak", default=None, help="qkvsel.leakcheck --out json")
    ap.add_argument("--show", type=int, default=0,
                    help="print what the first --cp level keeps for this many samples per task@length (evidence "
                         "sentences marked * and missed evidence marked -)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    spans = {}
    for path in args.spans:
        with open(path) as f:
            spans.update(json.load(f))
    samples = []
    for p in sorted({p for g in args.data for p in glob.glob(g)}):
        samples += data.load_samples([p])[: args.limit]
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    kept_all = {}  # (scorer, id, budget) -> bool
    for spec in args.scorers:
        name, spec = spec.split("=", 1)
        sc = scorers.load(spec, args.device)
        rows = defaultdict(lambda: defaultdict(list))
        cover = defaultdict(list)
        shown = defaultdict(int)
        for s in samples:
            sp_spans = (spans.get(s["id"]) or {}).get("gold_sp")
            if not sp_spans:
                continue
            _, off = scorers.target_offsets(tok, s["context"], qmodel.USER)
            sid = selection.sentence_ids(s["context"], off)
            sp = indicator(off, sp_spans)
            para = indicator(off, spans[s["id"]].get("gold_para", sp_spans))
            t = np.asarray(sc.score_tokens(s, off), dtype=np.float64)
            key = f"{s['task']}@{s['target_length']}"
            cover[key].append((cover_tokens(t, sid, sp), len(off)))
            for k in args.budgets:
                keep = selection.sent_keep(torch.from_numpy(t)[None].float(), torch.from_numpy(sid), k,
                                           sink=args.sink)[0].numpy()
                r = rows[key, k]
                r["sp"].append(keep[sp].mean())
                r["all"].append(bool(keep[sp].all()))
                r["para"].append(keep[para].mean())
                r["prec"].append(keep[para].sum() / max(keep.sum(), 1))
                kept_all[name, s["id"], k] = bool(keep[sp].all())
            levels = [("cp", x) for x in args.cp] + [("th", x) for x in args.th]
            for p in levels:
                keep = selection.sent_keep(torch.from_numpy(t)[None].float(), torch.from_numpy(sid),
                                           max(args.budgets) if args.cp_cap is None else args.cp_cap,
                                           sink=args.sink, **{p[0]: p[1]})[0].numpy()
                r = rows[key, f"{p[0]}{p[1]:g}"]
                r["sp"].append(keep[sp].mean())
                r["all"].append(bool(keep[sp].all()))
                r["para"].append(keep[para].mean())
                r["prec"].append(keep[para].sum() / max(keep.sum(), 1))
                r["n"].append(int(keep.sum()))
                if p == levels[0] and shown[key] < args.show:
                    shown[key] += 1
                    show(s, off, sid, keep, sp, t, key)
        print(f"\n== {name} ({spec}) ==")
        for key in sorted(cover):
            c = np.array(cover[key])
            print(f"{key}: tokens to cover all evidence: median {np.median(c[:, 0]):.0f}, 90th pct "
                  f"{np.percentile(c[:, 0], 90):.0f} (context {np.median(c[:, 1]):.0f})")
            for k in args.budgets:
                r = rows[key, k]
                print(f"  budget {k:>5}: sp {np.mean(r['sp']):.3f}  all {np.mean(r['all']):.3f}  "
                      f"para {np.mean(r['para']):.3f}  prec {np.mean(r['prec']):.3f}")
            for p in [f"cp{x:g}" for x in args.cp] + [f"th{x:g}" for x in args.th]:
                r = rows[key, p]
                print(f"  {p:<9}: sp {np.mean(r['sp']):.3f}  all {np.mean(r['all']):.3f}  "
                      f"para {np.mean(r['para']):.3f}  prec {np.mean(r['prec']):.3f}  tokens median "
                      f"{np.median(r['n']):.0f}, 90th pct {np.percentile(r['n'], 90):.0f}")
        del sc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not args.run:
        return
    lines, full = load_lines(args.run)
    names = {spec.split("=", 1)[0] for spec in args.scorers}
    if names:
        print(f"\n== {args.run}: score minus full (points), by whether the selection kept all the evidence ==")
        for name in sorted(names):
            pol = f"score_{name}:sent:s{args.sink}@renum"
            g = defaultdict(list)
            for x in lines:
                if x["policy"] != pol or (name, x["id"], x["budget"]) not in kept_all:
                    continue
                g[x["target_length"], x["budget"], kept_all[name, x["id"], x["budget"]]].append(
                    100 * (x["score"] - full[x["id"]]))
            if not g:
                print(f"{pol}: not in the run")
            for (ln, k) in sorted({(a, b) for a, b, _ in g}):
                parts = [f"{'all kept' if v else 'missed'} n={len(g[ln, k, v])} {np.mean(g[ln, k, v]):+.1f}"
                         for v in (True, False) if g[ln, k, v]]
                print(f"{pol} {ln}/{k}: " + " | ".join(parts))
    if args.leak:
        with open(args.leak) as f:
            leak = json.load(f)
        print(f"\n== {args.run}: score minus full (points), evidence never training evidence vs partly/all seen ==")
        g = defaultdict(list)
        for x in lines:
            share = leak.get(x["id"])
            if x["policy"] == "full" or share is None:
                continue
            g[x["policy"], x["budget"], share > 0].append(100 * (x["score"] - full[x["id"]]))
        for pol, k in sorted({(a, b) for a, b, _ in g}):
            un, seen = g[pol, k, False], g[pol, k, True]
            print(f"{pol:32s} {k:>5}: unseen n={len(un)} {np.mean(un) if un else float('nan'):+.1f} | "
                  f"seen n={len(seen)} {np.mean(seen) if seen else float('nan'):+.1f}")


if __name__ == "__main__":
    main()
