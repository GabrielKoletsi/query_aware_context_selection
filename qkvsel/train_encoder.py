"""Train a text-reading token selector on gold IG (any HF encoder backbone + a linear head; qkvsel.scorers loads it).

    python -m qkvsel.train_encoder --data "data/igtrain/*.jsonl" --run results/oracle/run24 \
        --backbone answerdotai/ModernBERT-base --window 8000 --out results/encoders/modernbert

Per sample: the context and the question (qkvsel.scorers.question_text) from the data file, and the gold IG of every
4B context token from <run>/contrib/<id>.npz (oracle.py --save_contrib [--contrib_sum], policy contrib_ig). The
target is moved to the encoder's own tokens through character offsets (mass-preserving: each 4B token's value goes to
the encoder token holding its first character) and made a distribution over the sample's context tokens:
    gold_ig      positive part of the IG summed over layers (default)
    gold_ig_abs  its absolute value
The encoder reads [start] question [sep] window [end] for consecutive windows of `--window` context tokens; the loss is
the cross-entropy between the target and the softmax of the head's scores over *all* the sample's windows (one
listwise loss per sample, so scores are comparable across windows, as top-k selection needs). --sp_weight adds a
binary loss on the supporting-fact tokens where the spans file has them. 1 sample in --holdout (by id hash) is held
out; every --eval_every steps it prints the held-out loss and the share of the target mass and of the supporting-fact
tokens in the top 3% / 10% of the context tokens, and keeps the best checkpoint (selector.pt + selector.json).

--unit sent (default; run28: gold IG ranked by whole sentences matches or beats the evidence with compressed
reading, scattered token groups do not): the target is per sentence (qkvsel.selection.sentence_ids on the encoder's
tokens), the positive part of the sentence's summed signed IG (as contrib_ig:sent ranks), and the model's sentence
score is the logsumexp of its tokens' scores, so exp(score) is a per-token mass whose sentence sums are what was
trained; the scorer then maps exp(score) to the 4B's tokens mass-preserving, for the :sent policies. Recall counts
the best sentences that fit in 3% / 10% of the tokens. --unit token: the per-token target and loss above.

--head sentx (qkvsel.scorers.SentenceHead): instead of a linear score per token, each sentence becomes the mean of its
tokens' encoder states; --local_layers transformer layers attend among the sentences of the same encoder window, then
--global_layers among all the sentences of the sample, across windows (what a linear head cannot do: judge a bridge
sentence by an entity found in another window); a linear layer gives the sentence logits the loss uses. The new
layers train at 10x the backbone's learning rate (a linear head: 30x).

Two ways to let a sentence be judged by what another window holds (e.g. hop 2 by the bridge entity in hop 1):
--head relay (design 2, qkvsel.scorers.RelayHead): --relay_layers blocks over the token states of all windows; in
each, the relay tokens (the question's token states, averaged over the windows, plus --slots learned vectors) attend
to every context token (gather), then every context token attends to the relay tokens only (broadcast): linear in the
context length, token-level, a score per token as the linear head.
--stage1 <dir> (design 1, qkvsel.scorers.RerankScorer): a trained selector shortlists the best sentences that fit in
--short_tokens of its tokens (cached in <dir>/shortlists_<n>.json; one pass of it over every sample first); this
encoder reads only the shortlist, joined in order (one window when it fits, so all kept sentences attend to each
other), and is trained on the gold IG of the shortlisted sentences. Recall is still of the whole context (the
shortlist can only lose what stage 1 left out; the held-out share it holds is printed first). Stage 1 was trained on
these samples, so its training shortlists are better than on new data.

--ev_mix x (unit sent): the sentence target becomes (1 - x) gold IG + x uniform over the evidence sentences. Gold IG
is spread out (a quarter of it outside the top 10% of tokens), so a selector matching it spreads its mass too and the
adaptive budget :cp<x> keeps ~everything (run30); the evidence target is sharp. Held-out keep@cp0.9 / sp@cp0.9: the
share of the context the best sentences holding 0.9 of the predicted mass take, and the evidence they keep.

The listwise loss matches a distribution, while the reader needs a set: every evidence sentence kept (selcheck's
"all"), with a cutoff that does not depend on how many pieces of evidence there are. Two extra terms (unit sent, on
the sentence logits u, evidence sentences = those holding any gold_sp token):
--bce_weight w: a binary cross-entropy per sentence, the mean over the evidence sentences and the mean over the
  others averaged (balanced), as Provence's per-token pruning loss. u becomes a log-odds, absolute, not just relative
  to the other sentences: the scorer then keeps it (scorers.mass_of) and the oracle's th<p> keeps sentences with
  sigmoid(u) >= p, however many pieces the evidence has.
--cover_weight w: softplus(margin + soft-max of the --cover_hard best distractors - soft-min of the evidence
  sentences) (log-mean-exp both): the weakest evidence sentence above the strongest distractors, the "all kept"
  condition, which an average over the evidence (the listwise loss) barely sees when one piece is weak.
--init <dir>: start from a trained selector's weights (same backbone and head), to fine-tune it with these terms.
Held-out with --bce_weight: keep@p0.5 / sp@p0.5 / all@p0.5, the sentences with sigmoid(u) >= 0.5.
"""
import argparse
import glob
import json
import math
import os
import random
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from qkvsel import model as qmodel, scorers, selection

TOP = (0.03, 0.10)
PRINTED = ("sp@0.03", "keep@cp0.9", "sp@cp0.9", "all@cp0.9", "keep@p0.5", "sp@p0.5", "all@p0.5")


def index(paths, run, target, ev_only=False):
    """[(path, byte offset, id)] of the samples with a contrib file holding the target; with ev_only (--ev_mix 1, the
    target is the evidence alone) also the samples without one that carry evidence (qkvsel.stdata)."""
    key = "contrib_ig"
    out = []
    for p in paths:
        with open(p, "rb") as f:
            off = 0
            for line in f:
                s = json.loads(line)
                c = os.path.join(run, "contrib", f"{s['id']}.npz")
                if (os.path.exists(c) and key in np.load(c).files) or (ev_only and s.get("evidence")):
                    out.append((p, off, s["id"]))
                off += len(line)
    return out


def identity(x):
    return x


def held_out(sid, every):
    return zlib.crc32(sid.encode()) % every == 0


def balanced(items, n):
    """At most n of items, taken round-robin over the tasks (the id's second field) so every task is held out, not
    just those of the first files."""
    by = {}
    for x in items:
        by.setdefault(x[2].split("-")[1], []).append(x)
    out, groups = [], list(by.values())
    for i in range(max((len(g) for g in groups), default=0)):
        out += [g[i] for g in groups if i < len(g)]
    return out[:n]


class Data(torch.utils.data.Dataset):
    def __init__(self, items, run, enc_tok, tok4b, window, target, spans, unit="sent", pieces=None, ev_mix=0.0,
                 ev_balance="sent"):
        self.items, self.run, self.enc_tok, self.tok4b = items, run, enc_tok, tok4b
        self.window, self.target, self.spans, self.unit, self.pieces = window, target, spans, unit, pieces
        self.ev_mix, self.ev_balance = ev_mix, ev_balance

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, off, sid = self.items[i]
        with open(path, "rb") as f:
            f.seek(off)
            s = json.loads(f.readline())
        ctx = s["context"]
        ids4, off4 = scorers.target_offsets(self.tok4b, ctx, qmodel.USER)
        c = os.path.join(self.run, "contrib", f"{sid}.npz")
        if os.path.exists(c):
            g = np.load(c)["contrib_ig"].astype(np.float32)
            g = g.sum(0) if g.ndim == 2 else g
        else:  # no gold IG record (evidence-only data, --ev_mix 1): the target is the evidence alone
            g = np.zeros(len(ids4), dtype=np.float32)
        t4 = np.abs(g) if self.target == "gold_ig_abs" else np.maximum(g, 0)
        assert len(ids4) == len(t4), (sid, len(ids4), len(t4))
        q = scorers.question_text(s)
        ev = (self.spans.get(sid) or {}).get("gold_sp") or s.get("evidence")
        inputs, where, enc_off = scorers.windows(self.enc_tok, q, ctx, self.window)
        t, sent, sp = self.targets(g, t4, off4, ctx, enc_off, ev)
        out = {"id": sid, "inputs": inputs, "where": where, "t": t, "sp": sp, "sid": sent}
        if self.pieces is not None:  # design 1, stage 2: only the stage-1 shortlist, targets restricted to it;
            pcs = self.pieces[sid]  # recall stays relative to the whole context (n_full, t_full, sp_full)
            out.update(n_full=len(enc_off), t_full=float(t.sum()), sp_full=float(sp.sum()) if sp is not None else 0.0)
            out["inputs"], out["where"], enc_off = scorers.short_windows(self.enc_tok, q, ctx, pcs, self.window)
            keep = scorers.inside(off4, pcs)
            out["t"], out["sid"], out["sp"] = self.targets(g * keep, t4 * keep, off4, ctx, enc_off, ev)
        return out

    def targets(self, g, t4, off4, ctx, enc_off, ev):
        sent = None
        if self.unit == "sent":  # the sentence's signed IG, summed, then its positive (abs) part
            sent = selection.sentence_ids(ctx, enc_off)
            t = scorers.transfer_mass(g, off4, enc_off, len(ctx))
            t = np.bincount(sent, weights=t, minlength=int(sent[-1]) + 1 if len(sent) else 0)
            t = np.abs(t) if self.target == "gold_ig_abs" else np.maximum(t, 0)
        else:
            t = scorers.transfer_mass(t4, off4, enc_off, len(ctx))
        sp = None
        if ev:
            sp = np.zeros(len(enc_off), dtype=np.float32)
            for b, e in ev:
                sp[(enc_off[:, 1] > b) & (enc_off[:, 0] < e)] = 1
        if self.ev_mix and sent is not None:  # (1 - x) gold IG + x the evidence target
            evs = (np.bincount(sent, weights=sp, minlength=len(t)) > 0) if sp is not None else np.zeros(len(t), bool)
            if evs.any():
                g_part = t / t.sum() if t.sum() > 0 else evs / evs.sum()
                t = (1 - self.ev_mix) * g_part + self.ev_mix * evidence_target(evs, sent, enc_off, ev,
                                                                                self.ev_balance)
            elif self.ev_mix >= 1:
                t = np.zeros_like(t)  # no evidence: nothing to learn (skipped)
        return t, sent, sp


def evidence_target(evs, sent, enc_off, ev, balance="sent"):
    """The evidence part of the target over sentences: uniform over the evidence sentences (balance "sent"), or
    each evidence piece (span) the same total, split over its sentences ("piece"): a 1-sentence fact then weighs as
    much as a 10-sentence turn, which a sentence-uniform target, and the cutoff after it, under-weights."""
    if balance == "sent":
        return evs / evs.sum()
    w = np.zeros(len(evs))
    for b, e in ev:
        ss = np.unique(sent[(enc_off[:, 1] > b) & (enc_off[:, 0] < e)])
        if len(ss):
            w[ss] += 1.0 / len(ss)
    return w / w.sum() if w.sum() > 0 else evs / evs.sum()


def forward(net, ex, device, win_batch, pad, window=None):
    """One sample, all windows (keeps the graph when grad is enabled): scores [n context tokens], or with a sentence
    head (net.sentx) the sentence logits [n sentences] from the token states of all windows."""
    out, q = [], []
    inputs, where = ex["inputs"], ex["where"]
    for b in range(0, len(inputs), win_batch):
        ids, mask = scorers.pad_batch(inputs[b: b + win_batch], pad)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            s = net(ids.to(device), mask.to(device))
        s = s if getattr(net, "relay", False) else s.float()
        out += [s[i, lo:hi] for i, (lo, hi) in enumerate(where[b: b + win_batch])]
        q += [s[i, :lo] for i, (lo, _) in enumerate(where[b: b + win_batch])]
    out = torch.cat(out)
    if getattr(net, "relay", False):  # relay head: the question's states (averaged over windows) relay the context
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return net.relay_logits(out, torch.stack(q).mean(0)).float()
    if not getattr(net, "sentx", False):
        return out
    sid = torch.from_numpy(ex["sid"]).to(device)
    win = torch.arange(len(sid), device=device) // window
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return net.sentence_logits(out, sid, win).float()


def group_logsumexp(scores, sid, n):
    """[n]: logsumexp of the scores of each group (sid [len(scores)] long, ids 0..n-1, every id present)."""
    m = torch.full((n,), float("-inf"), device=scores.device).scatter_reduce(0, sid, scores.detach(), "amax")
    return torch.zeros(n, device=scores.device).index_add_(0, sid, (scores - m[sid]).exp()).log() + m


def unit_scores(scores, ex, device):
    """The scores of the target's units: tokens, or sentences (logsumexp of their tokens)."""
    if ex.get("sid") is None:
        return scores
    return group_logsumexp(scores, torch.from_numpy(ex["sid"]).to(device), len(ex["t"]))


def evidence_sentences(ex, n):
    """bool [n]: the sentences holding any evidence token (None without evidence or sentence ids)."""
    if ex.get("sp") is None or ex.get("sid") is None:
        return None
    y = np.bincount(ex["sid"], weights=ex["sp"], minlength=n)[:n] > 0
    return y if y.any() else None


def set_terms(u, y, bce=0.0, cover=0.0, margin=1.0, hard=16):
    """The --bce_weight and --cover_weight terms on sentence logits u [n] (torch) with evidence y (bool numpy [n])."""
    yt = torch.from_numpy(y).to(u.device)
    pos, neg = u[yt], u[~yt]
    out = u.new_zeros(())
    if bce:
        out = out + bce * 0.5 * (F.softplus(-pos).mean() + (F.softplus(neg).mean() if len(neg) else 0.0))
    if cover and len(neg):
        weak = math.log(len(pos)) - torch.logsumexp(-pos, 0)  # soft-min (log-mean-exp of -u, negated)
        top = neg.topk(min(hard, len(neg))).values
        strong = torch.logsumexp(top, 0) - math.log(len(top))  # soft-max of the hardest distractors
        out = out + cover * F.softplus(margin + strong - weak)
    return out


def losses(scores, ex, device, sp_weight, sentx=False, bce=0.0, cover=0.0, margin=1.0, hard=16):
    """scores: token scores, or sentence logits (sentx)."""
    t = torch.from_numpy(ex["t"]).to(device).float()
    t = t / t.sum().clamp_min(1e-12)
    u = scores if sentx else unit_scores(scores, ex, device)
    loss = -(t * F.log_softmax(u, -1)).sum()
    if sp_weight and ex["sp"] is not None:
        loss = loss + sp_weight * F.binary_cross_entropy_with_logits(scores, torch.from_numpy(ex["sp"]).to(device))
    if bce or cover:
        y = evidence_sentences(ex, len(u))
        if y is not None:
            loss = loss + set_terms(u, y, bce, cover, margin, hard)
    return loss


def recall(scores, ex, sentx=False, calibrated=False):
    t = ex["t"] / max(ex.get("t_full", ex["t"].sum()), 1e-12)  # (stage 2: relative to the whole context)
    sp_tot = ex.get("sp_full", ex["sp"].sum() if ex["sp"] is not None else 0)
    out = {}
    if ex.get("sid") is not None:  # the best sentences (logsumexp, or the head's logits) that fit in f of the tokens
        sid = ex["sid"]
        u = scores if sentx else unit_scores(torch.from_numpy(scores), {"sid": sid, "t": ex["t"]},
                                             torch.device("cpu")).numpy()
        length = np.bincount(sid, minlength=len(t))
        for f in TOP:
            room, chosen = max(1, int(f * ex.get("n_full", len(sid)))), np.zeros(len(t), dtype=bool)
            for j in np.argsort(-u):
                if length[j] <= room:
                    chosen[j], room = True, room - length[j]
                if room <= 0:
                    break
            out[f"target@{f:g}"] = float(t[chosen].sum())
            if ex["sp"] is not None and sp_tot > 0:
                out[f"sp@{f:g}"] = float(ex["sp"][chosen[sid]].sum() / sp_tot)
        # adaptive budget (the oracle's :cp0.9): the best sentences until they hold 0.9 of the predicted mass
        prob = np.exp(u - u.max())
        prob /= prob.sum()
        order = np.argsort(-u)
        n_sel = int(np.searchsorted(np.cumsum(prob[order]), 0.9)) + 1
        chosen = np.zeros(len(t), dtype=bool)
        chosen[order[:n_sel]] = True
        out["keep@cp0.9"] = float(length[chosen].sum() / ex.get("n_full", len(sid)))
        if ex["sp"] is not None and sp_tot > 0:
            out["sp@cp0.9"] = float(ex["sp"][chosen[sid]].sum() / sp_tot)
            out["all@cp0.9"] = float(ex["sp"][chosen[sid]].sum() >= sp_tot - 1e-6)
        if calibrated:  # th0.5: the sentences with sigmoid(u) >= 0.5 (the best one always)
            chosen = u >= 0
            chosen[int(np.argmax(u))] = True
            out["keep@p0.5"] = float(length[chosen].sum() / ex.get("n_full", len(sid)))
            if ex["sp"] is not None and sp_tot > 0:
                out["sp@p0.5"] = float(ex["sp"][chosen[sid]].sum() / sp_tot)
                out["all@p0.5"] = float(ex["sp"][chosen[sid]].sum() >= sp_tot - 1e-6)
        return out
    order = np.argsort(-scores)
    for f in TOP:
        top = order[: max(1, int(f * len(order)))]
        out[f"target@{f:g}"] = float(t[top].sum())
        if ex["sp"] is not None and ex["sp"].any():
            out[f"sp@{f:g}"] = float(ex["sp"][top].sum() / ex["sp"].sum())
    return out


@torch.no_grad()
def evaluate(net, data, device, win_batch, pad, sp_weight, window=None, terms=None):
    """terms: the --bce_weight / --cover_weight settings (dict for losses), so the best checkpoint is by the loss
    trained on."""
    net.eval()
    sx = getattr(net, "sentx", False)
    terms = terms or {}
    ls, rs = [], []
    for ex in data:
        s = forward(net, ex, device, win_batch, pad, window)
        ls.append(float(losses(s, ex, device, 0, sx, **terms)))
        r = recall(s.cpu().numpy(), ex, sx, calibrated=bool(terms.get("bce")))
        if terms.get("bce") or terms.get("cover"):  # the listwise term alone, to see which term moves
            r["listwise"] = float(losses(s, ex, device, 0, sx))
        rs.append(r)
    net.train()
    keys = sorted({k for r in rs for k in r})
    by_task = {}  # task (from the id: <bench>-<task>-<length>-<i>) -> recall means, when there are several tasks
    for ex, r in zip(data, rs):
        by_task.setdefault(ex["id"].split("-")[1], []).append(r)
    by_task = {t: {k: float(np.mean([r[k] for r in v if k in r])) for k in keys} for t, v in sorted(by_task.items())}
    return float(np.mean(ls)), {k: float(np.mean([r[k] for r in rs if k in r])) for k in keys}, by_task


def shortlists(args, items, device):
    """{id: [(b, e)]}: the stage-1 selector's shortlist of every sample (character ranges), cached."""
    path = args.short_cache or os.path.join(args.stage1, f"shortlists_{args.short_tokens}.json")
    cache = {}
    if os.path.exists(path):
        with open(path) as f:
            cache = json.load(f)
    todo = [x for x in items if x[2] not in cache]
    if todo:
        sc = scorers.load(f"enc:{args.stage1}", str(device))
        if not isinstance(sc, scorers.Scorer) or getattr(sc.model, "sentx", False) or not sc.mass:
            raise SystemExit(f"{args.stage1}: stage 1 must be a unit-sent selector with a linear or relay head")
        print(f"stage-1 shortlists of {len(todo)} samples -> {path}", flush=True)
        for i, (p, off, sid) in enumerate(todo):
            with open(p, "rb") as f:
                f.seek(off)
                s = json.loads(f.readline())
            s1, off1 = sc.encoder_scores(scorers.question_text(s), s["context"])
            cache[sid] = scorers.shortlist(s["context"], off1, s1, args.short_tokens)
            if (i + 1) % 1000 == 0 or i + 1 == len(todo):
                print(f"  {i + 1}/{len(todo)}", flush=True)
                with open(path + ".tmp", "w") as f:
                    json.dump(cache, f)
                os.replace(path + ".tmp", path)
        del sc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {k: [tuple(x) for x in v] for k, v in cache.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="jsonl files (globs) of the record run")
    ap.add_argument("--run", required=True, help="oracle run with contrib/<id>.npz (contrib_ig)")
    ap.add_argument("--backbone", required=True, help="HF id or local dir of an encoder (AutoModel)")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spans", nargs="+", default=[], help="spans.json files (gold_sp) for --sp_weight and the sp "
                    "recall (samples without spans use the evidence stored in the sample)")
    ap.add_argument("--target", default="gold_ig", choices=["gold_ig", "gold_ig_abs"])
    ap.add_argument("--ev_mix", type=float, default=0.0,
                    help="unit sent: train on (1 - x) gold IG + x uniform over the evidence sentences (1: the evidence "
                         "alone); a sharp target, so the selector's own mass can set the budget (:cp<x>)")
    ap.add_argument("--ev_balance", default="sent", choices=["sent", "piece"],
                    help="--ev_mix's evidence target: uniform over evidence sentences, or equal per evidence piece")
    ap.add_argument("--unit", default="sent", choices=["sent", "token"], help="target and loss per sentence or token")
    ap.add_argument("--head", default="linear", choices=["linear", "sentx", "relay"],
                    help="linear: a score per token; sentx: sentence states -> local (same window) then global "
                         "(all windows) transformer layers -> a logit per sentence (qkvsel.scorers.SentenceHead); "
                         "relay: token states exchange information across windows through the question's tokens "
                         "and learned slots (qkvsel.scorers.RelayHead) -> a score per token")
    ap.add_argument("--local_layers", type=int, default=1)
    ap.add_argument("--global_layers", type=int, default=2)
    ap.add_argument("--relay_layers", type=int, default=2, help="relay head: gather + broadcast blocks")
    ap.add_argument("--slots", type=int, default=32, help="relay head: learned relay tokens besides the question's")
    ap.add_argument("--stage1", default=None,
                    help="design 1: train a stage-2 encoder that re-reads the shortlist of this trained selector "
                         "(a train_encoder --out dir, linear or relay head)")
    ap.add_argument("--short_tokens", type=int, default=6000, help="stage 1 shortlist, in its encoder's tokens")
    ap.add_argument("--short_cache", default=None,
                    help="json of the stage-1 shortlists (default <stage1>/shortlists_<short_tokens>.json; computed "
                         "for the samples it lacks)")
    ap.add_argument("--window", type=int, default=8000, help="context tokens per encoder window")
    ap.add_argument("--win_batch", type=int, default=4, help="windows per forward call")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-5, help="backbone learning rate (head: 30x linear, 10x sentx)")
    ap.add_argument("--sp_weight", type=float, default=0.0)
    ap.add_argument("--bce_weight", type=float, default=0.0,
                    help="balanced binary cross-entropy per sentence (calibrated log-odds, for the th<p> cutoff)")
    ap.add_argument("--cover_weight", type=float, default=0.0,
                    help="the weakest evidence sentence above the hardest distractors (softplus margin loss)")
    ap.add_argument("--cover_margin", type=float, default=1.0)
    ap.add_argument("--cover_hard", type=int, default=16, help="distractors in the cover term's soft-max")
    ap.add_argument("--init", default=None, help="start from this trained selector's selector.pt (a --out dir)")
    ap.add_argument("--keep", default="best", choices=["best", "last"],
                    help="checkpoint saved: the lowest held-out loss, or the last one (a fine-tune with --init whose "
                         "new terms raise the loss at first would otherwise keep the --init weights: step 0)")
    ap.add_argument("--holdout", type=int, default=20)
    ap.add_argument("--max_val", type=int, default=300, help="held-out samples evaluated")
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.ev_mix and args.unit != "sent":
        raise SystemExit("--ev_mix needs --unit sent")
    if (args.bce_weight or args.cover_weight) and args.unit != "sent":
        raise SystemExit("--bce_weight / --cover_weight need --unit sent")
    terms = {"bce": args.bce_weight, "cover": args.cover_weight, "margin": args.cover_margin, "hard": args.cover_hard}
    if args.head == "sentx" and (args.unit != "sent" or args.sp_weight):
        raise SystemExit("--head sentx needs --unit sent and no --sp_weight (it scores sentences, not tokens)")
    if args.stage1 and (args.unit != "sent" or args.head == "sentx"):
        raise SystemExit("--stage1 needs --unit sent and a linear or relay head")
    head = {"linear": {"type": "linear"},
            "sentx": {"type": "sentx", "local": args.local_layers, "global": args.global_layers},
            "relay": {"type": "relay", "layers": args.relay_layers, "slots": args.slots}}[args.head]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    from transformers import AutoTokenizer
    enc_tok = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=args.trust_remote_code)
    tok4b = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    for t in (enc_tok, tok4b):
        t.model_max_length = 10**9  # long contexts are split into windows here, not truncated
    spans = {}
    for path in args.spans:
        with open(path) as f:
            spans.update(json.load(f))
    paths = sorted({p for pat in args.data for p in glob.glob(pat)})
    items = index(paths, args.run, args.target, ev_only=args.ev_mix >= 1)
    val = balanced([x for x in items if held_out(x[2], args.holdout)], args.max_val)
    train = [x for x in items if not held_out(x[2], args.holdout)]
    random.shuffle(train)
    train = train[: args.n_train] if args.n_train else train
    if not train or not val:
        raise SystemExit(f"{len(train)} training and {len(val)} held-out samples in {args.run}")
    print(f"{len(train)} training, {len(val)} held-out samples; backbone {args.backbone}, window {args.window}, "
          f"unit {args.unit}",
          flush=True)
    pieces = shortlists(args, train + val, device) if args.stage1 else None
    mk = lambda xs: Data(xs, args.run, enc_tok, tok4b, args.window, args.target, spans, args.unit,  # noqa: E731
                         pieces, args.ev_mix, args.ev_balance)
    val_data = [mk(val)[i] for i in range(len(val))]
    if pieces is not None:  # what stage 2 can reach at all: its ceiling
        cov_t = np.mean([ex["t"].sum() / max(ex["t_full"], 1e-12) for ex in val_data])
        cov_sp = np.mean([ex["sp"].sum() / ex["sp_full"] for ex in val_data if ex["sp"] is not None and ex["sp_full"]])
        print(f"stage-1 shortlist ({args.short_tokens} tokens) holds {cov_t:.3f} of the held-out gold IG and "
              f"{cov_sp:.3f} of the evidence", flush=True)
    loader = torch.utils.data.DataLoader(mk(train), batch_size=None, shuffle=True, num_workers=args.workers,
                                         collate_fn=identity)

    net = scorers.EncoderSelector(args.backbone, args.trust_remote_code, head=head).to(device)
    if args.init:
        net.load_state_dict(torch.load(os.path.join(args.init, "selector.pt"), map_location=device, weights_only=True))
        print(f"initialized from {args.init}", flush=True)
    try:
        net.backbone.gradient_checkpointing_enable()
    except Exception as e:  # noqa: BLE001
        print(f"note: no gradient checkpointing ({e})")
    pad = enc_tok.pad_token_id if enc_tok.pad_token_id is not None else 0
    head_params = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": net.backbone.parameters(), "lr": args.lr},
                             {"params": head_params, "lr": args.lr * (30 if args.head == "linear" else 10)}],
                            weight_decay=0.01)
    total = max(1, int(args.epochs * len(train)))
    warm = max(1, total // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * max(0.0, 1 - i / total))
    os.makedirs(args.out, exist_ok=True)
    best = math.inf

    def report(step):
        nonlocal best
        loss, rec, by_task = evaluate(net, val_data, device, args.win_batch, pad, args.sp_weight, args.window, terms)
        print(f"step {step}: held-out loss {loss:.4f} " + " ".join(f"{k} {v:.3f}" for k, v in rec.items()), flush=True)
        if len(by_task) > 1:
            for t, r in by_task.items():
                print(f"  {t}: " + " ".join(f"{k} {r[k]:.3f}" for k in PRINTED if k in r),
                      flush=True)
        if args.keep == "last" or loss < best:
            best = min(best, loss)
            torch.save(net.state_dict(), os.path.join(args.out, "selector.pt"))
            with open(os.path.join(args.out, "selector.json"), "w") as f:
                json.dump({"backbone": args.backbone, "trust_remote_code": args.trust_remote_code,
                           "window": args.window, "target": args.target, "ev_mix": args.ev_mix, "ev_balance": args.ev_balance, "unit": args.unit, "head": head,
                           "sp_weight": args.sp_weight, "bce_weight": args.bce_weight,
                           "cover_weight": args.cover_weight, "cover_margin": args.cover_margin,
                           "cover_hard": args.cover_hard, "init": args.init, "step": step, "stage1": args.stage1,
                           "short_tokens": args.short_tokens if args.stage1 else None,
                           "val_loss": loss,
                           "recall": rec, "n_train": len(train)}, f, indent=1)

    report(0)
    if args.keep == "last":
        best = math.inf  # (step 0 is saved only until the next report)
    step, run_loss = 0, []
    while step < total:
        for ex in loader:
            if step >= total:
                break
            if not ex["t"].sum() > 0:
                continue
            loss = losses(forward(net, ex, device, args.win_batch, pad, args.window), ex, device, args.sp_weight,
                          net.sentx, **terms)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run_loss.append(loss.item())
            if step % 100 == 0:
                print(f"step {step}/{total}: train loss {np.mean(run_loss[-100:]):.4f}", flush=True)
            if step % args.eval_every == 0:
                report(step)
    report(step)
    print(f"best held-out loss {best:.4f}; saved {args.out}/selector.pt"
          + (" (the last checkpoint, --keep last)" if args.keep == "last" else ""))


if __name__ == "__main__":
    main()
