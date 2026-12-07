"""Window selection over the context part of the KV cache, inside Qwen3.5's full-attention layers.

The context (document) is prefilled once with plain sdpa. The prompt and the generated tokens then go through
`qkvsel_attention`, which can
  - record how much attention each context window gets (per layer, per query head), and
  - hide every context window except a selected subset (per layer, shared or per KV head).
Hiding is a mask on the logits: the result is exactly what the model would produce with only those windows in its
cache, but it is not faster. Compute savings are reported analytically (fraction of context keys attended); the
deployable path (CTL.fast, qkvsel.speed) holds only the kept K/V and measures real latency and memory.

Context = cache positions [0, ctx_len). Everything after it (prompt, generated tokens) is always visible, causally.
The DeltaNet layers are untouched: their recurrent state has already absorbed the whole context.
"""
import math
import re

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

NAME = "qkvsel"


class Controller:
    """Global state read by qkvsel_attention for the current sample. After the prefill the context K/V of every
    attention layer lives here (ctx_kv, batch 1); the cache holds only the tokens after it, one row per batch entry, so
    a batch of policies shares one copy of the context and differs only in its keep masks."""

    def __init__(self):
        self.active = False  # False: plain sdpa, used for the context prefill
        self.ctx_len = 0
        self.window = 32
        self.record = False
        self.stats = {}  # layer_idx -> {"mass", "mass_last", "max", "mean", "mass_t<tau>"}: [n_heads, n_windows] float32
        self.temps = (0.25, 0.5, 2.0)  # also record the window mass of softmax(logits / tau) for these temperatures
        self.ctx_kv = {}  # layer_idx -> (keys, values) of the context, [1, n_kv_heads, ctx_len, head_dim]
        self.batch = 1  # rows of the current query batch, one per keep set
        self.keep = {}  # layer_idx -> additive bias [batch, Hs, ctx_len] (0 / -inf), Hs in {1, n_kv}; absent = full
        self.row_chunk = 256  # batch rows * query rows per logits block (memory: heads * that * cache_len * 4 bytes)
        # layer_idx -> additive bias [ctx_len] on the context logits of every head and row, used for the contribution
        # oracle: a zero tensor with requires_grad gives d(objective)/d(bias_t) per context token (see Runner.gold_grad)
        self.grad_bias = {}
        # the deployable path (qkvsel.speed): every attention layer's cache is a model.PreallocLayer holding its whole
        # K/V (the kept context, then the tail) and attention is one sdpa call, no masks, stats or shared context
        self.fast = False
        # fast path only: called as on_layer(layer_idx, query, key, scaling) before a prompt pass (rows > 1) reaches a
        # layer's attention, so the selection can be made at layer L and applied to the layers after it in one pass
        self.on_layer = None
        # layerwise policies (oracle.py): one config per batch row (None: the row's keep set is fixed), used on the first
        # prompt pass after set_dyn. Each attention layer then scores the context with its own current query (computed
        # through the earlier layers' selections) and keeps the row's budget before attending; later passes (decode,
        # gold log-prob) reuse those keep sets. pca: (layer, rank) -> (basis, projected context keys), per sample.
        self.dyn = None
        self.dyn_done = set()
        self.pca = {}

    @property
    def n_windows(self):
        return -(-self.ctx_len // self.window)

    def start(self, ctx_len, window):
        self.ctx_len, self.window = ctx_len, window
        self.stats, self.keep, self.batch = {}, {}, 1
        self.dyn, self.dyn_done, self.pca = None, set(), {}

    def set_keep(self, keeps):
        """keeps: {layer_idx: bool [Hs, n_windows]} for one query, or a list of them for a batch (row i of the batch
        uses keeps[i]). Layers a keep set leaves out see the full context in that row."""
        if isinstance(keeps, dict):
            keeps = [keeps]
        self.batch = len(keeps)
        self.dyn, self.dyn_done = None, set()
        self.keep = {}
        for layer in sorted({l for k in keeps for l in k}):
            kws = [k.get(layer) for k in keeps]
            given = [kw for kw in kws if kw is not None]
            hs = max(kw.shape[0] for kw in given)
            bias = torch.zeros(len(kws), hs, self.ctx_len, dtype=torch.float32, device=given[0].device)
            for i, kw in enumerate(kws):
                if kw is not None:
                    tok = kw.repeat_interleave(self.window, dim=-1)[:, : self.ctx_len]
                    bias[i].masked_fill_(~tok.expand(hs, -1), float("-inf"))
            self.keep[layer] = bias

    def set_dyn(self, cfgs):
        """cfgs: one layerwise config (layerwise_config) or None per row of the batch given to set_keep."""
        assert len(cfgs) == self.batch, (len(cfgs), self.batch)
        self.dyn = cfgs if any(c is not None for c in cfgs) else None
        self.dyn_done = set()


CTL = Controller()


def layer_scores(layer, q, k, scaling, rank=None):
    """Attention mass the query rows give each context token at one layer, summed over rows and heads: [ctx_len]
    float32. q: [h, rows, d] (rotated), k: [hkv, ctx_len, d] (the context keys as cached). rank: score with q and k
    projected on the top `rank` principal directions of this layer's context keys (per KV head, uncentered: the
    directions that keep q.k best), as a deployment would with low-rank keys stored next to the model; the full keys
    stay elsewhere. The softmax runs over the context only."""
    h, rows, d = q.shape
    hkv, c, _ = k.shape
    g = h // hkv
    qg = q.float().reshape(hkv, g, rows, d)
    if rank:
        if (layer, rank) not in CTL.pca:
            basis, kp = [], []
            for j in range(hkv):
                kf = k[j].float()
                vecs = torch.linalg.eigh(kf.T @ kf)[1][:, -rank:]  # [d, rank]
                basis.append(vecs)
                kp.append(kf @ vecs)
            CTL.pca[layer, rank] = (torch.stack(basis), torch.stack(kp))
        basis, kp = CTL.pca[layer, rank]
    mass = torch.zeros(c, dtype=torch.float32, device=q.device)
    for j in range(hkv):
        if rank:
            logits = torch.einsum("gqr,tr->gqt", qg[j] @ basis[j], kp[j])
        else:
            logits = torch.einsum("gqd,td->gqt", qg[j], k[j].float())
        mass += torch.softmax(logits * scaling, dim=-1).sum((0, 1))
    return mass


def _dyn_select(layer, query, kc, scaling):
    """Layerwise selection at one layer, before it attends: writes CTL.keep[layer] for the configured rows."""
    b, c = query.shape[0], kc.shape[2]
    old = CTL.keep.get(layer)
    bias = torch.zeros(b, 1 if old is None else old.shape[1], c, dtype=torch.float32, device=query.device)
    if old is not None:
        bias.copy_(old.to(query.device))
    for i, cfg in enumerate(CTL.dyn):
        if cfg is None:
            continue
        s = layer_scores(layer, query[i], kc[0], scaling, cfg["rank"])[None]
        if cfg["g"]:
            s = gaussian(s, cfg["g"])
        keep = topk_keep(s, cfg["budget"], cfg["sink"], cfg["recent"])[0]
        bias[i] = 0
        bias[i].masked_fill_(~keep, float("-inf"))
    CTL.keep[layer] = bias
    CTL.dyn_done.add(layer)


def layerwise_config(policy, budget, sink=0, recent=0):
    """The per-row config of a layerwise policy (token budget; the run must use --window 1)."""
    o = parse_policy(policy)
    assert o["name"] == "layerwise", policy
    return {"budget": budget, "rank": o["pc"], "g": o["g"], "sink": sink if o["sink"] is None else o["sink"],
            "recent": recent if o["recent"] is None else o["recent"]}


def _pool(x, window, fill):
    """[..., C] -> [..., n_windows, window], padding the last window with `fill`."""
    c = x.shape[-1]
    pad = -c % window
    if pad:
        x = F.pad(x, (0, pad), value=fill)
    return x.view(*x.shape[:-1], -1, window)


def _record(layer, logits, last_row_in_chunk):
    """Accumulate window stats from one block of query rows. logits: [1, Hkv, G, rows, T] (context, then the tail).
    mass: softmax probability summed over each window (= exp(LSE over the window - LSE over the row)), summed over rows.
    mass_t<tau>: the same at temperature tau (tau < 1 moves toward the window's max token). max / mean: of the logits."""
    c, w = CTL.ctx_len, CTL.window
    lc = logits[..., :c]
    h = logits.shape[1] * logits.shape[2]
    s = CTL.stats.setdefault(layer, {})
    if not s:
        nw = -(-c // w)
        s["mass"] = torch.zeros(h, nw, dtype=torch.float32, device=logits.device)
        for tau in CTL.temps:
            s[f"mass_t{tau:g}"] = torch.zeros_like(s["mass"])
        s["max"] = torch.full_like(s["mass"], float("-inf"))
        s["mean"] = torch.zeros_like(s["mass"])
        s["rows"] = 0
    mass = _pool(torch.softmax(logits, dim=-1)[..., :c], w, 0.0).sum(-1)  # [1, Hkv, G, rows, nW]
    s["mass"] += mass.sum(-2).reshape(h, -1)
    if last_row_in_chunk:
        s["mass_last"] = mass[..., -1, :].reshape(h, -1).clone()
    del mass
    for tau in CTL.temps:
        mt = _pool(torch.softmax(logits / tau, dim=-1)[..., :c], w, 0.0).sum(-1)
        s[f"mass_t{tau:g}"] += mt.sum(-2).reshape(h, -1)
        del mt
    mx = _pool(lc, w, float("-inf")).amax(-1).amax(-2)
    counts = _pool(torch.ones(c, device=logits.device), w, 0.0).sum(-1)  # [nW]
    mean = (_pool(lc, w, 0.0).sum(-1) / counts).sum(-2)
    s["max"] = torch.maximum(s["max"], mx.reshape(h, -1))
    s["mean"] += mean.reshape(h, -1)
    s["rows"] += logits.shape[-2]


def qkvsel_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """query: [B, H, rows, d]; key/value: the tokens after the context only ([B, Hkv, n, d], from the cache's tail);
    the context K/V comes from CTL.ctx_kv and is shared by the B rows (read once per block, never copied)."""
    if not CTL.active:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
    if CTL.fast:
        if CTL.on_layer is not None and query.shape[2] > 1:
            CTL.on_layer(module.layer_idx, query, key, scaling)
        return fast_attention(query, key, value, scaling)
    b, h, q_len, d = query.shape
    hkv, n = key.shape[1], key.shape[2]
    g = h // hkv
    layer = module.layer_idx
    kc, vc = CTL.ctx_kv[layer]
    c = kc.shape[2]
    assert c == CTL.ctx_len, (c, CTL.ctx_len)
    if CTL.dyn is not None and q_len > 1 and layer not in CTL.dyn_done:
        _dyn_select(layer, query, kc, scaling)
    past = n - q_len  # tail tokens before this block of queries
    bias = CTL.keep.get(layer)
    if bias is not None:
        if bias.device != query.device:
            bias = CTL.keep[layer] = bias.to(query.device)
        assert bias.shape[0] == b, f"keep sets for {bias.shape[0]} rows, batch of {b}"
        bias = bias.view(b, bias.shape[1], 1, 1, c)
    assert not CTL.record or b == 1, "stats are recorded for a single query"
    qg = query.view(b, hkv, g, q_len, d)  # query head kv * g + j uses kv head kv, as in repeat_kv
    out = torch.empty(b, hkv, g, q_len, value.shape[-1], dtype=query.dtype, device=query.device)
    cols = torch.arange(n, device=query.device)
    gb = CTL.grad_bias.get(layer)

    def block(qb, key, value, gb, r0, r1):
        logits = torch.cat([torch.einsum("bkgqd,ktd->bkgqt", qb, kc[0]),
                            torch.einsum("bkgqd,bktd->bkgqt", qb, key)], dim=-1).float() * scaling
        rows = torch.arange(r0, r1, device=query.device) + past
        logits[..., c:].masked_fill_(cols[None, :] > rows[:, None], float("-inf"))
        if CTL.record:
            _record(layer, logits, r1 == q_len)
        if bias is not None:
            logits[..., :c] += bias
        if gb is not None:
            logits[..., :c] += gb
        probs = torch.softmax(logits, dim=-1).to(value.dtype)
        o = torch.einsum("bkgqt,ktd->bkgqd", probs[..., :c], vc[0]).float()
        return o + torch.einsum("bkgqt,bktd->bkgqd", probs[..., c:], value).float()

    step = max(1, CTL.row_chunk // b)
    for r0 in range(0, q_len, step):
        r1 = min(q_len, r0 + step)
        qb = qg[:, :, :, r0:r1]
        if torch.is_grad_enabled() and (qb.requires_grad or (gb is not None and gb.requires_grad)):
            # backward through 8 layers x [heads, rows, ctx] logits would hold several GB per layer: keep only the
            # block's inputs and recompute the logits in the backward pass
            o = checkpoint(block, qb, key, value, gb, r0, r1, use_reentrant=False)
        else:
            o = block(qb, key, value, gb, r0, r1)
        out[:, :, :, r0:r1] = o.to(out.dtype)
    return out.view(b, h, q_len, -1).transpose(1, 2).contiguous(), None


def fast_attention(query, key, value, scaling):
    """key/value: this layer's whole cache (context kept for it, then the tail). The query rows are the last q_len
    positions, causal among themselves; every cached context token is visible. Decode steps (q_len 1) need no mask."""
    q_len, n = query.shape[2], key.shape[2]
    mask = None
    if q_len > 1:
        mask = torch.ones(q_len, n, dtype=torch.bool, device=query.device).tril(n - q_len)
    o = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scaling,
                                       enable_gqa=key.shape[1] != query.shape[1])
    return o.transpose(1, 2).contiguous(), None


def _mask(*args, **kwargs):
    # qkvsel_attention builds its own causal mask; skip the [B, rows, ctx + rows] one transformers would allocate
    return None if CTL.active else sdpa_mask(*args, **kwargs)


def register():
    AttentionInterface.register(NAME, qkvsel_attention)
    AttentionMaskInterface.register(NAME, _mask)


# ---------------------------------------------------------------------------------------------------------------
# Selection policies. All of them pick windows from the stats of the full-attention run of the same prompt.
#
#   full                       no selection
#   oracle_layer[:opts]        every layer keeps its own top-k windows (upper bound, not realizable)
#   oracle_sum[:opts]          one shared top-k from the attention mass summed over all 8 layers (not realizable)
#   from_layer:L[:opts]        layers <= L full; layers > L keep the top-k of layer L. Realizable: with full attention
#                              up to L, layer L's scores in a sparse run equal those of the full run.
#   contrib[:opts]             contribution oracle (not realizable: uses the answer): one shared top-k, all layers, of
#                              d log p(answer) / d b_t summed over the 8 layers, b_t a bias on context token t's
#                              attention logits (every head and row). Positive: keeping t helps the answer; negative:
#                              a distractor. First order at full attention (Runner.gold_grad); signed by default.
#   contrib_ig[:opts]          the same with integrated gradients: the gradient integrated along a path that fades the
#                              whole context in, from hidden to full attention (oracle.contrib_grads), i.e. the effect
#                              of the token being there rather than of a little more attention to it (the first-order
#                              gradient saturates when the model is already confident)
#   contrib_decoy[:opts]       control: contrib toward a wrong answer (another sample's gold, same task and length). If
#                              this makes the model say the decoy, gradient selection can steer the answer and the
#                              contrib gains are partly answer knowledge, not evidence (decoy_hit in the results)
#   cascade:A:B[:m<n>][:g<s>]  qkvsel.speed only (the deployable path): layers <= A full; layer A's mass picks n x the
#                              budget (default m4) for the layers A < l <= B; layer B, attending to that set only,
#                              re-ranks it and keeps the budget for the layers after B. Realizable in one pass because
#                              layer B's scores come from the sparse run, which the masked oracle does not record.
#   learned_<name>[:L][:opts]  a trained selector's per-token score (oracle.py --selectors name=path, from
#                              qkvsel.train_selector; inputs: the full run's per-head attention mass). Without L: all
#                              8 layers (realizable with one extra full-attention prompt pass, since the context K/V
#                              does not depend on the selection); with L: the layers after L, and the selector may only
#                              read layers <= L (one pass, like from_layer:L)
#   draft_<name>[:L][:opts]    a smaller model's attention (oracle.py --drafts name=model, same tokenizer): the mass its
#                              query rows give each context token in its full-attention run, per layer summed over
#                              heads and normalized; without L the sum over its attention layers, with L its layer L
#                              alone. Selects in all of the 4B's attention layers; no training
#   score_<name>[:opts]        a text-reading scorer's per-token scores (oracle.py --scorers name=spec, qkvsel.scorers:
#                              XProvence zero-shot, or an encoder trained by qkvsel.train_encoder), all layers
#   layerwise[:pc<r>][:opts]   oracle.py, --window 1: every attention layer, before attending, scores the context with
#                              its own query of this pass (computed through the earlier layers' selections, as a
#                              deployment would, not taken from the full run like oracle_layer) and keeps the budget.
#                              pc<r>: scores from rank-r PCA projections of the layer's keys (the deployable version:
#                              low-rank keys on the GPU, the full K/V elsewhere, only the kept tokens fetched). Takes g,
#                              s, r; no windows or per-head options
#   random[:opts]              k random windows, all layers
#   recent[:opts]              the k windows right before the prompt, all layers
#
# opts, any order, separated by ':'
#   agg   how a layer's attention over a window becomes a score, summed over heads and query tokens:
#         mass (softmax mass = exp of the window's LSE, the default), t<tau> (mass at temperature tau, e.g. t0.5),
#         mass_last (last prompt token only), gmean (sum over heads of log mass: a geometric mean, every head must
#         agree), max (max logit over tokens, rows and heads), mean (mean logit)
#   ph    select per KV head (GQA group) instead of one set shared by all heads
#   cum   from_layer:L only: score with the normalized sum over all attention layers <= L (all of them run with full
#         attention anyway), instead of layer L alone
#   sm<n> sliding span: score each position by the sum of the scores over the n tokens centred on it, then take the
#         top-k positions. With --window 1 this selects variable-length spans around attention peaks, with no fixed
#         window boundaries (sm1 / no sm: plain top-k tokens). A box filter: an isolated peak becomes a flat plateau.
#   g<s>  the same with a Gaussian low-pass filter (sigma = s tokens): the scores become hills, one level cuts all of
#         them so the kept tokens add up to the budget, and a taller hill gives a wider span
#   seg<c> exact span-cost selection on the raw scores: the B tokens maximising sum(score) - lambda * #spans, with
#         lambda = c times the score at the cut level (a new span costs as much as c tokens at that level, so gaps
#         shorter than ~c are bridged and weak isolated peaks are dropped). Two-state Viterbi as a max-plus scan,
#         with a binary search on the per-token price so the selection fits the budget.
#   o<n>  with g: shift the Gaussian so a peak spreads n tokens further forward than back (o-<n>: backward); for text
#         where the attended key comes before the content that is needed ("X = 123", "Paris is the capital of")
#   p<x>  raise the scores to the power x before filtering (p0.5: compress the heavy-tailed mass, so weaker but
#         consistent attention counts more against a few huge spikes)
#   mx<n> max filter: each position gets the highest score within n tokens centred on it (spans around peaks ranked
#         by peak height), the alternative to summing (g, sm), which favours clusters of moderate peaks
#   abs   contrib only: rank by |gradient| (anything the answer is sensitive to) instead of the signed gradient
#   only  gold_* only: keep the evidence alone (at most the budget), no attention fill; with s<n>/r<n> also the first
#         / last n windows (the attention sink and the end of the context), e.g. gold_sp:only:s4
#   cp<x> with sent: adaptive budget: sentences best first only until they hold x of the total positive score
#         (the selector's own probability mass for a score_ policy trained per sentence), no fill; the budget is a cap.
#         A selector that keeps the evidence among many distractors (run27 + selcheck) can keep fewer tokens.
#         Budget 0 (oracle.py --budgets 0) removes the cap: the cutoff alone decides how many tokens are kept
#   th<p> with sent, for a selector trained with train_encoder --bce_weight (its sentence logit u is a calibrated
#         log-odds, and the scorer keeps it absolute: a sentence's summed token score is exp(u)): keep every sentence
#         with sigmoid(u) >= p, best first, no fill; the budget is a cap (0: none). Unlike cp, the number kept does not
#         depend on how the probability is shared out among the evidence pieces
#   s<n>  windows always kept at the start of the context (default: --sink); r<n> the same at the end (--recent)
#   w<n>  select windows of n tokens (a multiple of the run's window); s/r then count these larger windows
#   sent  select whole sentences (--window 1; oracle.py records each context token's sentence: a line, or a piece of one
#         ending in . ! or ?, at most SENT_MAX tokens): a sentence scores the sum of its tokens' scores (after p / g),
#         sentences are taken best first while they fit in the budget. sentm: by the mean score instead (score per
#         token: favours short, dense sentences). Not with sm / mx / seg.
# The budget counts the forced windows. Default: none forced (attention mass picks the sink and the last window anyway;
# run1 forced one of each).
# ---------------------------------------------------------------------------------------------------------------

AGGS = ("mass", "max", "mean", "mass_last", "gmean")
# policy name = the stats key of its per-window gradient. Targets: contrib, contrib_ig the gold answer (full attention's
# own answer when it is right); *_decoy another sample's answer; contrib_ig_self full attention's answer, right or not
# (no label needed). contrib_ig* integrate the gradient, the others take it at full attention.
CONTRIB = ("contrib", "contrib_ig", "contrib_decoy", "contrib_ig_decoy", "contrib_ig_self")
# The known evidence (oracle.py --spans, from qkvsel.hotpot_spans): hotpot's supporting sentences, its 2 gold
# paragraphs, or every occurrence of the answer string; vartrack's 5 assignment lines (gold_sp) or every mention of
# the 5 variables (gold_ans). Kept in all attention layers. The rest of the budget is filled by
# layer-19 attention mass (Gaussian sigma 16, as from_layer:19:g16); with :only nothing else is kept.
GOLD = ("gold_sp", "gold_para", "gold_ans")


def parse_policy(policy):
    name, *args = policy.split(":")
    o = {"name": name, "src": None, "agg": "mass", "ph": False, "cum": False, "sm": None, "g": None, "seg": None,
         "sink": None, "recent": None, "win": None, "o": 0, "p": None, "mx": None, "abs": False, "only": False,
         "src2": None, "m": 4, "pc": None, "sent": None, "cp": None, "th": None}
    for a in args:
        if (name in ("from_layer", "cascade") or name.startswith(("learned_", "draft_"))) and o["src"] is None \
                and a.isdigit():
            o["src"] = int(a)
        elif name == "cascade" and o["src2"] is None and a.isdigit():
            o["src2"] = int(a)
        elif name == "cascade" and re.fullmatch(r"m[0-9]+", a):
            o["m"] = int(a[1:])
        elif a in AGGS or re.fullmatch(r"t[0-9.]+", a):
            o["agg"] = a
        elif a in ("ph", "cum", "abs", "only"):
            o[a] = True
        elif a in ("sent", "sentm"):
            o["sent"] = "sum" if a == "sent" else "mean"
        elif re.fullmatch(r"sm[0-9]+", a):
            o["sm"] = int(a[2:])
        elif re.fullmatch(r"seg[0-9.]+", a):
            o["seg"] = float(a[3:])
        elif re.fullmatch(r"g[0-9.]+", a):
            o["g"] = float(a[1:])
        elif re.fullmatch(r"o-?[0-9]+", a):
            o["o"] = int(a[1:])
        elif name == "layerwise" and re.fullmatch(r"pc[0-9]+", a):
            o["pc"] = int(a[2:])
        elif re.fullmatch(r"p[0-9.]+", a):
            o["p"] = float(a[1:])
        elif re.fullmatch(r"cp[0-9.]+", a):
            o["cp"] = float(a[2:])
        elif re.fullmatch(r"th[0-9.]+", a):
            o["th"] = float(a[2:])
        elif re.fullmatch(r"mx[0-9]+", a):
            o["mx"] = int(a[2:])
        elif re.fullmatch(r"[srw][0-9]+", a):
            o[{"s": "sink", "r": "recent", "w": "win"}[a[0]]] = int(a[1:])
        else:
            raise ValueError(f"bad option {a!r} in policy {policy!r}")
    if o["cp"] is not None and (not o["sent"] or not 0 < o["cp"] <= 1):
        raise ValueError(f"cp<x> needs sent and 0 < x <= 1: {policy!r}")
    if o["th"] is not None and (not o["sent"] or not 0 < o["th"] < 1 or o["cp"] is not None):
        raise ValueError(f"th<p> needs sent, 0 < p < 1 and no cp: {policy!r}")
    if o["sent"] and (o["sm"] or o["mx"] or o["seg"] is not None or name == "layerwise"):
        raise ValueError(f"sent does not combine with sm / mx / seg / layerwise: {policy!r}")
    if name == "from_layer" and o["src"] is None:
        raise ValueError(f"from_layer needs a layer: {policy!r}")
    if name == "cascade" and (o["src2"] is None or o["src2"] <= o["src"]):
        raise ValueError(f"cascade needs two layers, A < B: {policy!r}")
    return o


def coarsen(stats, f):
    """Stats of windows f times larger (max: max, mean: mean, rows: kept, everything else: sum)."""
    if f == 1:
        return stats
    out = {}
    for layer, s in stats.items():
        out[layer] = {}
        for key, x in s.items():
            if key in ("rows", "sent"):
                out[layer][key] = x
                continue
            fill = float("-inf") if key == "max" else 0.0
            pad = -x.shape[-1] % f
            y = F.pad(x, (0, pad), value=fill).view(*x.shape[:-1], -1, f)
            out[layer][key] = y.amax(-1) if key == "max" else y.mean(-1) if key == "mean" else y.sum(-1)
    return out


def window_scores(stats, layer, agg="mass", per_head=False, n_kv=None):
    """[Hs, nW] score from one layer's stats; Hs = n_kv if per_head else 1."""
    s = stats[layer]
    if agg == "mean":
        x = s["mean"] / max(s["rows"], 1)
    elif agg == "gmean":
        x = s["mass"].clamp_min(1e-30).log()
    elif agg.startswith("t"):
        key = f"mass_{agg}"
        if key not in s:
            raise KeyError(f"{key} was not recorded in this run (temperatures: {[k for k in s if k.startswith('mass_t')]})")
        x = s[key]
    else:
        x = s[agg]
    h, nw = x.shape
    x = x.view(n_kv, h // n_kv, nw) if per_head else x.view(1, h, nw)
    return x.amax(1) if agg == "max" else x.sum(1)


def smooth(scores, n):
    """[Hs, nW] -> sum of each position's n-wide centred neighbourhood (zero beyond the context)."""
    if n <= 1:
        return scores
    x = F.pad(scores.float()[:, None], (n // 2, n - 1 - n // 2))
    return F.avg_pool1d(x, n, stride=1)[:, 0] * n


def gaussian(scores, sigma, offset=0.0):
    """[Hs, nW] -> Gaussian low-pass filtered scores (sigma in windows, zero beyond the context). offset > 0 shifts the
    kernel so that a peak spreads its score to the positions after it: a span reaches further forward than back."""
    if sigma <= 0:
        return scores
    r = max(1, math.ceil(4 * sigma + abs(offset)))
    x = torch.arange(-r, r + 1, device=scores.device, dtype=torch.float32)
    # conv1d correlates: out[j] = sum_t kern[t] * s[j + t - r], so kern at x = t - r weights the score x positions
    # after j; a peak at i should reach j = i + offset, i.e. weight peaks at x = -offset
    kern = torch.exp(-0.5 * ((x + offset) / sigma) ** 2)
    kern /= kern.sum()
    return F.conv1d(scores.float()[:, None], kern[None, None], padding=r)[:, 0]


def maxfilter(scores, n):
    """[Hs, nW] -> max over each position's n-wide centred neighbourhood: every peak lifts its neighbourhood to its own
    height (spans of fixed width around peaks, ranked by peak height; contrast with sums, which favour clusters)."""
    if n <= 1:
        return scores
    x = F.pad(scores.float()[:, None], (n // 2, n - 1 - n // 2), value=float("-inf"))
    return F.max_pool1d(x, n, stride=1)[:, 0]


def _maxplus(x, y):
    """Max-plus product of [..., 2, 2] matrices: (x * y)[i, j] = max_k x[i, k] + y[k, j]."""
    return (x[..., :, :, None] + y[..., None, :, :]).amax(-2)


def _scan(m):
    """Inclusive prefix products p[t] = m[t] * m[t-1] * ... * m[0] (max-plus), in log2(T) vectorized steps."""
    p, d = m, 1
    while d < p.shape[0]:
        p = torch.cat([p[:d], _maxplus(p[d:], p[:-d])])
        d *= 2
    return p


def span_select(s, mu, lam):
    """Exact argmax over sets S of sum_{t in S} (s_t - mu) - lam * (number of contiguous runs in S); bool [T].
    Two states per token (0 = outside, 1 = inside a span); entering a span costs lam. Forward and backward max-plus
    scans give, for each token, the best total of any solution with that token inside; the token is kept if that
    equals the optimum."""
    g = s - mu
    t = s.shape[0]
    m = torch.zeros(t, 2, 2, dtype=s.dtype, device=s.device)
    m[:, 1, 0] = g - lam  # outside -> inside: open a span
    m[:, 1, 1] = g  # inside -> inside
    fwd = _scan(m)[:, :, 0]  # best value ending at t in each state, starting outside
    opt = fwd[-1].max()
    bwd = _scan(m.transpose(-1, -2).flip(0)).amax(-1).flip(0)  # bwd[t]: best from state at t-1 over steps t..T-1
    bwd = torch.cat([bwd[1:], torch.zeros(1, 2, dtype=s.dtype, device=s.device)])
    tol = 1e-9 * (1.0 + opt.abs())
    return fwd[:, 1] + bwd[:, 1] >= opt - tol


def span_keep(scores, k, c, iters=40):
    """[Hs, nW] -> bool [Hs, nW]: per row, the largest span_select solution with at most k positions, lambda = c * mu
    (mu: the per-position price found by binary search). Scores are clamped at 0 and scaled to mean 1."""
    out = []
    for row in scores.double():
        s = row.clamp_min(0)
        s = s / s.mean().clamp_min(1e-30)
        lo, hi = 0.0, float(s.max()) + 1.0
        best = torch.zeros_like(s, dtype=torch.bool)
        for _ in range(iters):
            mu = 0.5 * (lo + hi)
            sel = span_select(s, mu, c * mu)
            if int(sel.sum()) > k:
                lo = mu
            else:
                hi, best = mu, sel
        out.append(best)
    return torch.stack(out)


SENT_MAX = 64
_SENT_END = re.compile(r"[.!?][\"')\]]*\s+|\n+")


def sentence_ids(context, off, max_len=SENT_MAX):
    """Sentence id of every context token (off [n, 2]: its character offsets into context). A sentence ends at a newline
    or at . ! ? (plus closing quotes / brackets) followed by whitespace; a token belongs to the sentence holding its
    first non-space character (byte-level BPE tokens carry the space before a word), a whitespace-only token to the
    sentence it ends; sentences longer than max_len tokens are split into pieces of max_len."""
    import numpy as np
    ends = np.array([m.end() for m in _SENT_END.finditer(context)], dtype=np.int64)
    off = np.asarray(off, dtype=np.int64).reshape(-1, 2)
    n = len(context)
    space = np.frombuffer(np.array([c.isspace() for c in context] + [False]), dtype=bool)
    pos = np.where(~space, np.arange(n + 1), n + 1)
    nxt = np.minimum.accumulate(pos[::-1])[::-1]  # the first non-space character at or after each position
    b = np.clip(off[:, 0], 0, n)
    first = np.where(nxt[b] < off[:, 1], nxt[b], b)
    sid = np.searchsorted(ends, first, side="right")
    out = np.empty(len(sid), dtype=np.int64)
    nxt, prev, run = -1, None, 0
    for i, x in enumerate(sid):
        if x != prev or run == max_len:
            nxt, run = nxt + 1, 0
        prev, run = x, run + 1
        out[i] = nxt
    return out


def sent_keep(scores, sid, k, sink=0, recent=0, how="sum", cp=None, th=None):
    """bool [Hs, n] (window 1): whole sentences (sid [n] long, consecutive ids) taken by their summed (or mean) score,
    best first, while they fit in the k tokens left after the forced sink / recent tokens; then any room left is filled
    with the best single tokens (so the budget is used, as by the other policies). With cp (0 < cp <= 1): stop as soon
    as the taken sentences hold cp of the total (positive) score, and fill nothing: k is then only a cap, and k <= 0
    means no cap at all. With th (0 < th < 1; scores of a calibrated selector, see th<p>): take sentences while their
    probability tot / (1 + tot) is at least th (the best one always), and fill nothing."""
    hs, n = scores.shape
    if k <= 0:
        if cp is None and th is None:
            raise ValueError("budget 0 (no cap) needs a cp<x> or th<p> cutoff")
        k = n
    if k >= n and cp is None and th is None:
        return torch.ones(hs, n, dtype=torch.bool, device=scores.device)
    k = min(k, n)
    sid = sid.to(scores.device)
    nsent = int(sid.max()) + 1
    length = torch.bincount(sid, minlength=nsent)
    forced = torch.zeros(n, dtype=torch.bool, device=scores.device)
    forced[:sink] = True
    if recent:
        forced[-recent:] = True
    keep = forced.expand(hs, n).clone()
    for h in range(hs):
        s = scores[h].float().nan_to_num(0.0)
        tot = torch.zeros(nsent, device=s.device).index_add_(0, sid, s)
        rank = tot / length if how == "mean" else tot
        free = k - int(forced.sum())
        chosen = torch.zeros(nsent, dtype=torch.bool)
        order = rank.argsort(descending=True)
        pos = tot.clamp_min(0)
        goal, got = (cp * float(pos.sum()), 0.0) if cp is not None else (None, 0.0)
        floor = th / (1 - th) if th is not None else None  # sigmoid(u) >= th  <=>  exp(u) >= th / (1 - th)
        for j, ln in zip(order.tolist(), length[order].tolist()):
            if free <= 0 or (goal is not None and got >= goal and chosen.any()):
                break
            if floor is not None and float(tot[j]) < floor and chosen.any():
                continue  # (by sum the rest are lower too; by mean a later one may pass)
            if ln <= free:
                chosen[j] = True
                free -= ln
                got += float(pos[j])
        keep[h] |= chosen.to(s.device)[sid]
        if cp is not None or th is not None:
            continue
        left = k - int(keep[h].sum())
        if left > 0:
            keep[h, s.masked_fill(keep[h], float("-inf")).topk(left).indices] = True
    return keep


def topk_keep(scores, k, sink=0, recent=0):
    """bool [Hs, nW] keeping the top-k windows per row (sink and recent windows forced, counted in k)."""
    hs, nw = scores.shape
    if k >= nw:
        return torch.ones(hs, nw, dtype=torch.bool, device=scores.device)
    forced = torch.zeros(nw, dtype=torch.bool, device=scores.device)
    forced[:sink] = True
    if recent:
        forced[-recent:] = True
    keep = forced.expand(hs, nw).clone()
    free = k - int(forced.sum())
    if free > 0:
        s = scores.float().masked_fill(forced, float("-inf"))
        keep.scatter_(1, s.topk(free, dim=1).indices, True)
    return keep


def build_keep(policy, stats, attn_layers, n_kv, budget, window, sink=0, recent=0, seed=0, device="cpu"):
    """Returns {layer_idx: bool [Hs, n_windows]} in windows of `window` tokens (the stats' window) for a budget in
    tokens. An empty dict = full attention everywhere."""
    o = parse_policy(policy)
    name = o["name"]
    sink = sink if o["sink"] is None else o["sink"]
    recent = recent if o["recent"] is None else o["recent"]
    win = o["win"] or window
    assert win % window == 0, f"window {win} is not a multiple of the run's window {window}"
    f = win // window
    nw = stats[attn_layers[0]]["mass"].shape[-1]
    st = coarsen(stats, f)
    nwc = -(-nw // f)
    if budget <= 0 and o["cp"] is None and o["th"] is None:
        raise ValueError(f"budget 0 (no cap) needs a cp<x> cutoff: {policy!r}")
    k = budget // win if budget > 0 else nwc
    if name == "full" or (k >= nwc and o["cp"] is None and o["th"] is None):
        return {}
    agg, ph = o["agg"], o["ph"]
    sm = 1
    if o["sm"]:
        assert o["sm"] % win == 0, f"sm{o['sm']} is not a multiple of the selection window {win}"
        sm = o["sm"] // win

    def fine(kc):  # coarse keep -> keep in the run's windows
        return kc.repeat_interleave(f, dim=-1)[:, :nw] if f > 1 else kc

    def top(scores):
        if o["p"] is not None:
            scores = scores.float().clamp_min(0) ** o["p"]
        if o["seg"] is not None:
            kc = span_keep(scores, k, o["seg"])
            kc[:, :sink] = True
            if recent:
                kc[:, -recent:] = True
            return fine(kc)
        if o["g"]:
            scores = gaussian(scores, o["g"] / win, o["o"] / win)
        if o["sent"]:
            if "sent" not in st[attn_layers[0]] or win != 1:
                raise KeyError(f"{policy}: sent needs --window 1 and the sentence ids (oracle.py records them)")
            return sent_keep(scores, st[attn_layers[0]]["sent"], k, sink, recent, o["sent"], o["cp"], o["th"])
        if o["mx"]:
            assert o["mx"] % win == 0, f"mx{o['mx']} is not a multiple of the selection window {win}"
            scores = maxfilter(scores, o["mx"] // win)
        return fine(topk_keep(smooth(scores, sm), k, sink, recent))

    def normsum(ls):
        return sum(window_scores(st, l, agg, ph, n_kv) / window_scores(st, l, agg, ph, n_kv).abs()
                   .sum(-1, keepdim=True).clamp_min(1e-12) for l in ls)

    if name == "oracle_layer":
        return {l: top(window_scores(st, l, agg, ph, n_kv)) for l in attn_layers}
    if name == "oracle_sum":
        keep = top(normsum(attn_layers))
        return {l: keep for l in attn_layers}
    if name == "from_layer":
        src = o["src"]
        sc = normsum([l for l in attn_layers if l <= src]) if o["cum"] else window_scores(st, src, agg, ph, n_kv)
        keep = top(sc)
        return {l: keep for l in attn_layers if l > src}
    if name in CONTRIB:
        if name not in st[attn_layers[0]]:
            raise KeyError(f"{name} needs the gradient stats (oracle.py computes them when such a policy runs)")
        sc = sum(st[l][name] for l in attn_layers)
        keep = top(sc.abs() if o["abs"] else sc)
        return {l: keep for l in attn_layers}
    if name in GOLD:
        if name not in st[attn_layers[0]]:
            raise KeyError(f"{name} needs the evidence spans (oracle.py --spans, from qkvsel.hotpot_spans)")
        ind = (st[attn_layers[0]][name] > 0).float()  # [1, nwc]
        if o["only"]:  # the evidence (the first windows of it past the budget) plus any forced sink/recent windows
            forced = torch.zeros_like(ind, dtype=torch.bool)
            forced[:, :sink] = True
            if recent:
                forced[:, -recent:] = True
            ind = ind.masked_fill(forced, 0)
            kk = max(0, min(k - int(forced.sum()), int(ind.sum())))
            keep = forced.clone()
            if kk:
                pos = torch.arange(ind.shape[-1], device=ind.device, dtype=torch.float32) / ind.shape[-1]
                keep |= topk_keep(ind * 2 - pos, kk)
            keep = fine(keep)
        else:
            src = max([l for l in attn_layers if l <= 19], default=attn_layers[-1])
            fill = gaussian(window_scores(st, src, "mass"), 16 / win)
            fill = fill / fill.amax(-1, keepdim=True).clamp_min(1e-30)
            keep = fine(topk_keep(ind * 2 + fill, k, sink, recent))
        return {l: keep for l in attn_layers}
    if name.startswith("learned_"):
        if name not in st[attn_layers[0]]:
            raise KeyError(f"{name} needs its selector (oracle.py --selectors)")
        keep = top(st[attn_layers[0]][name])
        src = o["src"]
        return {l: keep for l in attn_layers if src is None or l > src}
    if name.startswith("draft_"):
        key = name if o["src"] is None else f"{name}@{o['src']}"
        if key not in st[attn_layers[0]]:
            raise KeyError(f"{key} needs its draft model (oracle.py --drafts)")
        keep = top(st[attn_layers[0]][key])
        return {l: keep for l in attn_layers}
    if name.startswith("score_"):
        if name not in st[attn_layers[0]]:
            raise KeyError(f"{name} needs its scorer (oracle.py --scorers)")
        keep = top(st[attn_layers[0]][name])
        return {l: keep for l in attn_layers}
    if name == "layerwise":
        raise ValueError("layerwise policies select during the query pass: oracle.py (layerwise_config, CTL.set_dyn)")
    if name == "random":
        gen = torch.Generator().manual_seed(seed)
        keep = fine(topk_keep(torch.rand(1, nwc, generator=gen).to(device), k, sink, recent))
        return {l: keep for l in attn_layers}
    if name == "recent":
        keep = fine(topk_keep(torch.arange(nwc, device=device, dtype=torch.float32)[None], k, sink, recent))
        return {l: keep for l in attn_layers}
    raise ValueError(f"unknown policy {policy}")


def attended_fraction(keep, attn_layers, n_windows, window, ctx_len):
    """Mean over attention layers of the fraction of context keys each layer attends to (1 = full)."""
    fr = []
    for l in attn_layers:
        if l not in keep:
            fr.append(1.0)
            continue
        tok = keep[l].repeat_interleave(window, dim=-1)[:, :ctx_len]
        fr.append(tok.float().mean().item())
    return sum(fr) / len(fr)
