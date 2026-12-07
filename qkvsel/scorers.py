"""Text-reading token scorers (oracle.py --scorers name=spec; policies score_<name>): an encoder reads the question
and the context in windows of its own tokens and gives every context token a keep score, mapped to the 4B's tokens
through character offsets (any tokenizer works).

Specs:
    xprovence[:<window>[:<repo>]]   XProvence (naver/xprovence-reranker-bgem3-v2: an XLM-RoBERTa reranker with a
                                    token pruning head, trained on MS MARCO passages), zero-shot. Input as in its own
                                    code: [CLS] normalized question [SEP] window [EOS]; score = P(keep) of each token.
                                    Its weights are loaded into a plain XLM-RoBERTa + head (its remote code needs spacy,
                                    unused here). Licence CC BY-NC-ND 4.0: research use. Default window 2048 tokens
    enc:<dir>[:<w>[:<w1>]]          a selector trained by qkvsel.train_encoder (any backbone, any head; a stage-2
                                    encoder (--stage1) loads its stage 1 too: RerankScorer), window as trained unless
                                    given (w1: the stage-1 window of a rerank). Trained per sentence (unit sent): its scores are logits of a per-token mass,
                                    so exp(score) is moved to the 4B's tokens mass-preserving and the :sent policies'
                                    sentence sums are the trained sentence scores
    bm25[:<chunk>]                  zero-shot lexical retrieval: Okapi BM25 (k1 1.5, b 0.75, IDF over the context's own
                                    segments) of the question against each segment of the context
    emb:<model>[:<chunk>]           zero-shot dense retrieval: cosine of the question's and each segment's embedding.
                                    <model>: lfm (LiquidAI/LFM2.5-Embedding-350M: first-token pooling, "query: " /
                                    "document: " prompts, 512 tokens, remote code), bgem3 (BAAI/bge-m3: CLS pooling, no
                                    prompts), or an HF id (first-token pooling, no prompts)
Every window holds the question (truncated to 256 tokens) and the next `window` context tokens; windows do not overlap.
The retrieval scorers score segments of the 4B's context tokens: sentences (as the :sent policies cut them) or, with
<chunk>, consecutive chunks of that many tokens; every token gets its segment's score, so rank them with :sentm (mean
= the segment's score) or with :g16 for chunks.
"""
import json
import math
import os
import re
import string
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

XPROVENCE = "naver/xprovence-reranker-bgem3-v2"


def amp_dtype(device):
    """Autocast dtype: bf16 where the GPU has it natively (A100: compute capability 8.0+), fp16 on older GPUs (V100);
    QKV_AMP=fp16 / bf16 overrides (to compare the two on one GPU)."""
    want = os.environ.get("QKV_AMP")
    if want:
        return {"fp16": torch.float16, "bf16": torch.bfloat16}[want]
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.get_device_capability(dev) < (8, 0):
        return torch.float16
    return torch.bfloat16


def question_text(sample):
    """The question alone: the text after 'Question:' when the query has one (QA, vartrack), else the whole query."""
    q = sample["query"]
    return q.split("Question:", 1)[1].strip() if "Question:" in q else q.strip()


def xp_normalize(s):
    """XProvence's question normalization (its training data was normalized this way)."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def special_ids(tok):
    """(start, sep, end) token ids for [start] question [sep] window [end], falling back to bos/eos."""
    start = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    end = tok.eos_token_id if tok.eos_token_id is not None else sep
    return start, sep, end


def windows(tok, question, context, window, q_max=256):
    """Encoder inputs for one sample: (list of id lists, list of (first, last) positions of the context tokens in each
    input, encoder token character offsets [n, 2] into context)."""
    enc = tok(context, add_special_tokens=False, return_offsets_mapping=True)
    q = tok(question, add_special_tokens=False).input_ids
    return windows_of(tok, q, enc.input_ids, enc.offset_mapping, window, q_max)


def windows_of(tok, q, ids, offsets, window, q_max=256):
    """windows() from the question's and the context's token ids (and the context's offsets) already computed."""
    off = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
    q = q[:q_max]
    start, sep, end = special_ids(tok)
    head = [x for x in [start] if x is not None] + q + [x for x in [sep] if x is not None]
    tail = [end] if end is not None else []
    inputs, where = [], []
    for b in range(0, len(ids), window):
        w = ids[b: b + window]
        inputs.append(head + w + tail)
        where.append((len(head), len(head) + len(w)))
    return inputs, where, off


def pad_batch(chunk, pad):
    """(ids [b, n], attention mask [b, n]) of a list of id lists, right-padded."""
    n = max(len(x) for x in chunk)
    ids = torch.full((len(chunk), n), pad, dtype=torch.long)
    mask = torch.zeros(len(chunk), n, dtype=torch.long)
    for i, x in enumerate(chunk):
        ids[i, : len(x)] = torch.tensor(x)
        mask[i, : len(x)] = 1
    return ids, mask


def short_windows(tok, question, context, pieces, window, q_max=256):
    """windows() over only the text of pieces ([(b, e)] sorted, disjoint character ranges of context), joined in
    order; the returned offsets are into context (tokens over a join are cut at their piece's end)."""
    text = "".join(context[b:e] for b, e in pieces)
    inputs, where, off = windows(tok, question, text, window, q_max)
    return inputs, where, piece_offsets(off, pieces)


def piece_offsets(off, pieces):
    """Offsets into the joined text of pieces -> offsets into the context (short_windows)."""
    if not len(pieces):
        return off
    cum = np.cumsum([0] + [e - b for b, e in pieces])
    starts, ends = np.array([b for b, _ in pieces]), np.array([e for _, e in pieces])
    k = np.clip(np.searchsorted(cum, off[:, 0], side="right") - 1, 0, len(pieces) - 1)
    o = off + (starts[k] - cum[k])[:, None]
    o[:, 1] = np.minimum(o[:, 1], ends[k])
    return o


def inside(off, pieces):
    """bool [n]: tokens (off [n, 2]) whose first character is in one of pieces ([(b, e)] sorted, disjoint)."""
    if not len(pieces):
        return np.zeros(len(off), dtype=bool)
    starts, ends = np.array([b for b, _ in pieces]), np.array([e for _, e in pieces])
    k = np.searchsorted(starts, off[:, 0], side="right") - 1
    return (k >= 0) & (off[:, 0] < ends[np.maximum(k, 0)])


def shortlist(context, off, logits, budget):
    """Design 1, stage 1: the best sentences (logsumexp of their tokens' logits) that fit in `budget` encoder tokens,
    as sorted, merged character ranges [(b, e)] of context (a sentence runs from its first token to the next
    sentence's first token)."""
    if not len(off):
        return []
    sid = sentence_ids_of(context, off)
    m = int(sid[-1]) + 1
    mx = np.full(m, -np.inf)
    np.maximum.at(mx, sid, logits)
    score = np.log(np.bincount(sid, weights=np.exp(logits - mx[sid]), minlength=m)) + mx
    length = np.bincount(sid, minlength=m)
    chosen, room = np.zeros(m, dtype=bool), budget
    for j in np.argsort(-score):
        if length[j] <= room:
            chosen[j], room = True, room - length[j]
        if room <= 0:
            break
    first = np.flatnonzero(np.r_[True, np.diff(sid) != 0])
    starts = off[first, 0].copy()
    starts[0] = 0
    ends = np.r_[starts[1:], len(context)]
    pieces = []
    for j in np.flatnonzero(chosen):
        if pieces and pieces[-1][1] == starts[j]:
            pieces[-1][1] = int(ends[j])
        else:
            pieces.append([int(starts[j]), int(ends[j])])
    return [tuple(p) for p in pieces]


class RerankScorer:
    """Design 1 (an encoder trained with train_encoder --stage1): stage 1 (a trained selector) ranks the sentences of
    the whole context; the best that fit in short_tokens of its tokens are read again together, in their original
    order, by stage 2 (one window when it fits: every kept sentence attends to every other, e.g. both hops of a
    question). Kept sentences get stage 2's mass; the others stage 1's, scaled far below, so they rank after."""

    def __init__(self, stage1, stage2, short_tokens):
        self.stage1, self.stage2, self.short_tokens = stage1, stage2, short_tokens

    def score_tokens(self, sample, tgt_off):
        ctx, q = sample["context"], question_text(sample)
        s1, off1 = self.stage1.encoder_scores(q, ctx)
        pieces = shortlist(ctx, off1, s1, self.short_tokens)
        s2, off2 = self.stage2.encoder_scores(q, ctx, pieces)
        m1 = transfer_mass(np.exp(s1 - s1.max()), off1, tgt_off, len(ctx)) if len(s1) else np.zeros(len(tgt_off))
        m2 = transfer_mass(mass_of(s2, getattr(self.stage2, "absolute", False)), off2, tgt_off, len(ctx)) if len(s2) \
            else np.zeros(len(tgt_off))
        return np.where(inside(tgt_off, pieces), m2, 1e-20 * m1).astype(np.float32)


def mass_of(s, absolute=False):
    """Per-token mass exp(s) of a selector's token logits. Shifted by the max (only the ratios matter for top-k and cp),
    unless absolute: a selector trained with --bce_weight has calibrated sentence log-odds u = logsumexp of its tokens'
    logits, so a sentence's summed mass exp(u) gives sigmoid(u) back (the th<p> cutoff). Clipped below exp(80)."""
    if not len(s):
        return s
    return np.exp(np.minimum(s, 80.0)) if absolute else np.exp(s - s.max())


def to_target_tokens(enc_scores, enc_off, tgt_off, n_chars, reduce="max"):
    """Per-token scores of one tokenization (enc_off [n, 2] char offsets) -> another (tgt_off [m, 2]): the max (or sum)
    over the encoder tokens whose characters overlap each target token. Tokens without characters get -inf / 0."""
    fill = -np.inf if reduce == "max" else 0.0
    char = np.full(n_chars + 1, fill, dtype=np.float32)
    owner = np.full(n_chars + 1, -1, dtype=np.int64)
    for i, (b, e) in enumerate(enc_off):
        if e > b:
            owner[b:e] = i
    has = owner >= 0
    char[has] = enc_scores[owner[has]]
    out = np.full(len(tgt_off), fill, dtype=np.float32)
    for j, (b, e) in enumerate(tgt_off):
        if e > b:
            seg = char[b:e]
            out[j] = seg.max() if reduce == "max" else seg.sum()
    return out


def target_offsets(tok4b, context, prefix):
    """Character offsets into context of the 4B's context tokens (the context is tokenized as prefix + context)."""
    enc = tok4b(prefix + context, add_special_tokens=False, return_offsets_mapping=True)
    off = np.asarray(enc.offset_mapping, dtype=np.int64).reshape(-1, 2) - len(prefix)
    return enc.input_ids, np.clip(off, 0, len(context))


class XProvenceHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import XLMRobertaModel
        self.roberta = XLMRobertaModel(config, add_pooling_layer=False)
        self.token_classifier = nn.Linear(config.hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        h = self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return torch.softmax(self.token_classifier(h).float(), -1)[..., 1]


class Scorer:
    """score(sample) -> float32 [n context chars-mapped tokens of the given tokenization]: see score_tokens."""

    def __init__(self, kind, model, tok, window, normalize_q=False, batch=8, mass=False):
        self.kind, self.model, self.tok, self.window = kind, model, tok, window
        self.normalize_q, self.batch, self.mass = normalize_q, batch, mass
        self.absolute = False  # calibrated sentence log-odds (train_encoder --bce_weight): see mass_of
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def encoder_scores(self, question, context, pieces=None):
        """(scores per encoder context token [n], their char offsets [n, 2]); with pieces ([(b, e)] character ranges)
        only the text of those pieces is read (short_windows)."""
        q = xp_normalize(question) if self.normalize_q else question
        if pieces is not None:
            inputs, where, off = short_windows(self.tok, q, context, pieces, self.window)
        else:
            inputs, where, off = windows(self.tok, q, context, self.window)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        if getattr(self.model, "relay", False):
            ctx_h, q_h = [], []
            for b in range(0, len(inputs), self.batch):
                ids, mask = pad_batch(inputs[b: b + self.batch], pad)
                with torch.autocast(self.device.type, dtype=amp_dtype(self.device), enabled=self.device.type == "cuda"):
                    h = self.model(ids.to(self.device), mask.to(self.device))
                for i, (lo, hi) in enumerate(where[b: b + self.batch]):
                    ctx_h.append(h[i, lo:hi])
                    q_h.append(h[i, :lo])
            with torch.autocast(self.device.type, dtype=amp_dtype(self.device), enabled=self.device.type == "cuda"):
                s = self.model.relay_logits(torch.cat(ctx_h), torch.stack(q_h).mean(0))
            return s.float().cpu().numpy(), off
        out = []
        for b in range(0, len(inputs), self.batch):
            ids, mask = pad_batch(inputs[b: b + self.batch], pad)
            with torch.autocast(self.device.type, dtype=amp_dtype(self.device), enabled=self.device.type == "cuda"):
                s = self.model(ids.to(self.device), mask.to(self.device)).float().cpu().numpy()
            for i, (lo, hi) in enumerate(where[b: b + self.batch]):
                out.append(s[i, lo:hi])  # [w] scores, or [w, d] hidden states (sentence head)
        return (np.concatenate(out) if out else np.zeros(0, np.float32)), off

    def score_tokens(self, sample, tgt_off):
        """Scores of the target tokenization's context tokens (tgt_off: their char offsets into sample["context"])."""
        s, off = self.encoder_scores(question_text(sample), sample["context"])
        if getattr(self.model, "sentx", False):  # sentence head: one logit per sentence, as a per-token mass
            ctx = sample["context"]
            sid = torch.from_numpy(sentence_ids_of(ctx, off))
            win = torch.arange(len(sid)) // self.window
            with torch.no_grad(), torch.autocast(self.device.type, dtype=amp_dtype(self.device),
                                                 enabled=self.device.type == "cuda"):
                lg = self.model.sentence_logits(torch.from_numpy(s).to(self.device), sid.to(self.device),
                                                win.to(self.device)).float().cpu().numpy()
            length = np.bincount(sid.numpy(), minlength=len(lg))
            tok_mass = (np.exp(lg - lg.max()) / np.maximum(length, 1))[sid.numpy()]
            return transfer_mass(tok_mass, off, tgt_off, len(ctx)).astype(np.float32)
        if self.mass:  # logits of a per-token mass (unit sent): move exp(s) so sentence sums are kept
            return transfer_mass(mass_of(s, self.absolute), off, tgt_off, len(sample["context"])).astype(np.float32)
        t = to_target_tokens(s, off, tgt_off, len(sample["context"]))
        ok = np.isfinite(t)
        t[~ok] = t[ok].min() if ok.any() else 0.0  # tokens no encoder token covers (whitespace, specials)
        return t


def transfer_mass(values, src_off, dst_off, n_chars):
    """Mass-preserving map of per-token values from one tokenization (src_off [m, 2]) to another (dst_off [n, 2]): each
    source token's value goes to the destination token holding its first character (or the next one after it)."""
    owner = np.full(n_chars + 1, -1, dtype=np.int64)
    dst = np.asarray(dst_off, dtype=np.int64).reshape(-1, 2)
    ln = np.clip(dst[:, 1] - dst[:, 0], 0, None)
    if ln.sum():
        tok_i = np.repeat(np.arange(len(dst)), ln)
        chars = np.repeat(dst[:, 0] - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(ln.sum())
        np.maximum.at(owner, chars, tok_i)  # where tokens overlap, the later one (as assigning in order would)
    # characters outside every destination token (spaces some tokenizers drop) -> the next destination token
    pos = np.where(owner >= 0, np.arange(n_chars + 1), n_chars + 1)
    nxt_pos = np.minimum.accumulate(pos[::-1])[::-1]
    nxt = np.append(owner, -1)[nxt_pos]
    out = np.zeros(len(dst_off), dtype=np.float64)
    starts = np.clip(src_off[:, 0], 0, n_chars)
    tgt = nxt[starts]
    ok = (tgt >= 0) & (src_off[:, 1] > src_off[:, 0])
    np.add.at(out, tgt[ok], np.asarray(values, dtype=np.float64)[ok])
    return out


def load_xprovence(repo=XPROVENCE, window=2048, device="cpu"):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, XLMRobertaConfig
    local = os.path.isdir(repo)
    path = (lambda f: os.path.join(repo, f)) if local else (lambda f: hf_hub_download(repo, f))
    cfg = XLMRobertaConfig.from_pretrained(repo)
    net = XProvenceHead(cfg)
    state = load_file(path("model.safetensors"))
    missing, _ = net.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("roberta.pooler")]
    assert not missing, f"XProvence weights missing {missing[:5]}"
    tok = AutoTokenizer.from_pretrained(repo)
    tok.model_max_length = 10**9
    assert window + 256 + 4 <= cfg.max_position_embeddings - 2, f"window {window} too long for {repo}"
    return Scorer("xprovence", net.to(device).eval(), tok, window, normalize_q=True)


def sentence_ids_of(context, off):
    from qkvsel import selection
    return selection.sentence_ids(context, off)


def sinusoid(n, d, device):
    pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(n, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = ang.sin(), ang.cos()[:, : d // 2]
    return pe


class SentenceHead(nn.Module):
    """Sentence-level transformer head (--head sentx). Each sentence = the mean of its tokens' encoder states, plus a
    sinusoidal position (sentence order); `local` layers attend only among the sentences of the same encoder window
    (a sentence belongs to the window of its first token), then `global` layers among all the sentences of the context,
    across windows; a linear layer gives one logit per sentence."""

    def __init__(self, d, local=1, glob=2, heads=8):
        super().__init__()
        mk = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True,  # noqa: E731
                                                norm_first=True)
        self.local = nn.ModuleList([mk() for _ in range(local)])
        self.glob = nn.ModuleList([mk() for _ in range(glob)])
        self.pos_scale = nn.Parameter(torch.tensor(0.1))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def forward(self, h, sid, win):
        """h [n, d] context token states, sid [n] sentence ids 0..m-1 (consecutive), win [n] window of each token."""
        m = int(sid.max()) + 1
        cnt = torch.bincount(sid, minlength=m).clamp_min(1).to(h.dtype)
        x = torch.zeros(m, h.shape[-1], device=h.device, dtype=h.dtype).index_add_(0, sid, h) / cnt[:, None]
        x = (x + self.pos_scale * sinusoid(m, h.shape[-1], h.device).to(h.dtype))[None]
        if self.local:
            swin = torch.full((m,), torch.iinfo(torch.long).max, device=h.device).scatter_reduce(0, sid, win, "amin")
            blocked = swin[:, None] != swin[None, :]  # True: may not attend
            for layer in self.local:
                x = layer(x, src_mask=blocked)
        for layer in self.glob:
            x = layer(x)
        return self.out(self.norm(x[0]))[:, 0]


class CrossBlock(nn.Module):
    """x attends to mem only (pre-norm cross-attention + feed-forward, both residual). The output projections start
    at zero, so a new block is the identity."""

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.nx, self.nm, self.nf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        for lin in (self.o, self.ff[2]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x, mem):
        (n, d), m, h = x.shape, mem.shape[0], self.heads
        q = self.q(self.nx(x)).view(n, h, -1).transpose(0, 1)  # [h, n, dh]
        k, v = self.kv(self.nm(mem)).view(m, 2, h, -1).permute(1, 2, 0, 3)  # [h, m, dh] each
        a = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None])[0]
        x = x + self.o(a.transpose(0, 1).reshape(n, d))
        return x + self.ff(self.nf(x))


class RelayHead(nn.Module):
    """Relay head (--head relay): context information crosses windows through a few relay tokens, at a cost linear
    in the context length. Relay tokens = the question's token states (averaged over the windows, each of which
    encoded the question) + `slots` learned vectors. Each of `layers` blocks: gather (the relay tokens attend to all
    the context tokens of the sample, across windows: e.g. find the bridge entity), then broadcast (every context token
    attends to the relay tokens only, not to other context tokens: e.g. a hop-2 sentence sees which entity hop 1
    named). A linear layer gives each context token's score, as the linear head does."""

    def __init__(self, d, layers=2, slots=32, heads=8):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(slots, d) * 0.02)
        self.gather = nn.ModuleList([CrossBlock(d, heads) for _ in range(layers)])
        self.bcast = nn.ModuleList([CrossBlock(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def forward(self, h, q):
        """h [n, d] the context token states (all windows), q [lq, d] the question's token states -> scores [n]."""
        r = torch.cat([q, self.slots.to(q.dtype)])
        for g, b in zip(self.gather, self.bcast):
            r = g(r, h)
            h = b(h, r)
        return self.out(self.norm(h))[:, 0]


def pretrained_encoder(name, trust_remote_code=False, mlm_fallback=True):
    """The pretrained encoder body (AutoModel) with every weight loaded. Some checkpoints are saved from their
    masked-LM wrapper under a prefix the bare model class does not strip (LFM2.5-Encoder: keys "lfm2.*", while
    AutoModel's Lfm2BidirectionalModel expects none), which would silently leave a randomly initialized model; then
    the masked-LM class is loaded and its body taken. Raises if weights are still missing."""
    from transformers import AutoModel, AutoModelForMaskedLM
    used = lambda keys: [k for k in keys if not k.startswith("pooler.")]  # noqa: E731  (the pooler is never used)
    m, info = AutoModel.from_pretrained(name, trust_remote_code=trust_remote_code, output_loading_info=True)
    missed = used(info["missing_keys"])
    if not missed:
        return m
    if not mlm_fallback:
        raise RuntimeError(f"{name}: {len(missed)} weights missing from the checkpoint, e.g. {missed[:5]}")
    mlm, info = AutoModelForMaskedLM.from_pretrained(name, trust_remote_code=trust_remote_code,
                                                     output_loading_info=True)
    missing = [k for k in used(info["missing_keys"]) if not k.startswith(("lm_head", "decoder", "head.", "cls."))]
    if missing:
        raise RuntimeError(f"{name}: {len(missing)} weights missing from the checkpoint, e.g. {missing[:5]}")
    body = getattr(mlm, mlm.base_model_prefix)
    print(f"note: {name} loaded through {type(mlm).__name__}.{mlm.base_model_prefix} (AutoModel missed "
          f"{len(missed)} weights)", flush=True)
    return body


class EncoderSelector(nn.Module):
    """A backbone (AutoModel) + a head. head None / {"type": "linear"}: one keep score per token. {"type": "sentx",
    "local": L, "global": G}: forward returns the token states and sentence_logits() scores sentences (SentenceHead).
    Used by qkvsel.train_encoder."""

    def __init__(self, backbone, trust_remote_code=False, config=None, head=None):
        super().__init__()
        from transformers import AutoModel
        if config is not None:
            self.backbone = AutoModel.from_config(config, trust_remote_code=trust_remote_code)
        else:
            self.backbone = pretrained_encoder(backbone, trust_remote_code)
        d = self.backbone.config.hidden_size
        self.head_cfg = head or {"type": "linear"}
        self.sentx = self.head_cfg["type"] == "sentx"
        self.relay = self.head_cfg["type"] == "relay"
        if self.sentx:
            self.shead = SentenceHead(d, self.head_cfg.get("local", 1), self.head_cfg.get("global", 2),
                                      self.head_cfg.get("heads", 8))
        elif self.relay:
            self.rhead = RelayHead(d, self.head_cfg.get("layers", 2), self.head_cfg.get("slots", 32),
                                   self.head_cfg.get("heads", 8))
        else:
            self.head = nn.Linear(d, 1)

    def forward(self, input_ids, attention_mask):
        """Token scores [b, n], or with a sentence / relay head the token states [b, n, d]."""
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return h if self.sentx or self.relay else self.head(h)[..., 0]

    def sentence_logits(self, h, sid, win):
        return self.shead(h, sid, win)

    def relay_logits(self, h, q):
        return self.rhead(h, q)


def load_encoder(path, window=None, device="cpu", window1=None):
    from transformers import AutoConfig, AutoTokenizer
    with open(os.path.join(path, "selector.json")) as f:
        cfg = json.load(f)
    trc = cfg.get("trust_remote_code", False)
    config = AutoConfig.from_pretrained(cfg["backbone"], trust_remote_code=trc)  # the backbone's own config and code
    if os.environ.get("QKV_ENC_ATTN"):  # e.g. flex_attention: ModernBERT's local layers skip the blocks outside
        config._attn_implementation = os.environ["QKV_ENC_ATTN"]  # their window (sdpa runs them dense, masked)
    net = EncoderSelector(None, trc, config=config, head=cfg.get("head"))
    net.load_state_dict(torch.load(os.path.join(path, "selector.pt"), map_location="cpu", weights_only=True))
    tok = AutoTokenizer.from_pretrained(cfg["backbone"], trust_remote_code=trc)
    tok.model_max_length = 10**9
    if net.sentx and window and window != cfg["window"]:
        raise ValueError(f"{path}: a sentence head was trained with window {cfg['window']} (its local layers see one "
                         "window)")
    sc = Scorer("enc", net.to(device).eval(), tok, window or cfg["window"], mass=cfg.get("unit") == "sent")
    sc.absolute = bool(cfg.get("bce_weight"))
    if cfg.get("stage1"):  # design 1: this encoder re-reads the shortlist of a stage-1 selector
        return RerankScorer(load_encoder(cfg["stage1"], window1, device=device), sc, cfg["short_tokens"])
    return sc


def segments(context, tgt_off, chunk=0):
    """Segments of the 4B's context tokens: [(first, end)] token ranges, sentences (selection.sentence_ids) or chunks."""
    n = len(tgt_off)
    if chunk:
        return [(b, min(b + chunk, n)) for b in range(0, n, chunk)]
    from qkvsel import selection
    sid = selection.sentence_ids(context, tgt_off)
    cut = np.flatnonzero(np.diff(sid)) + 1
    starts = np.concatenate([[0], cut]) if n else np.zeros(0, np.int64)
    return list(zip(starts.tolist(), np.append(starts[1:], n).tolist()))


def segment_texts(context, tgt_off, segs):
    return [context[tgt_off[b][0]: tgt_off[e - 1][1]] for b, e in segs]


def broadcast(scores, segs, n):
    out = np.zeros(n, dtype=np.float32)
    for v, (b, e) in zip(scores, segs):
        out[b:e] = v
    return out


_WORD = re.compile(r"\w+")


def bm25(query, docs, k1=1.5, b=0.75):
    """Okapi BM25 of query against each of docs (lowercased \\w+ words; IDF over docs)."""
    toks = [_WORD.findall(d.lower()) for d in docs]
    n = len(docs)
    if not n:
        return np.zeros(0, np.float32)
    avg = max(1e-9, sum(map(len, toks)) / n)
    df = Counter(w for t in toks for w in set(t))
    q = set(_WORD.findall(query.lower()))
    idf = {w: math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) for w in q if df[w]}
    out = np.zeros(n, dtype=np.float32)
    for i, t in enumerate(toks):
        if not idf:
            break
        tf = Counter(w for w in t if w in idf)
        norm = k1 * (1 - b + b * len(t) / avg)
        out[i] = sum(idf[w] * c * (k1 + 1) / (c + norm) for w, c in tf.items())
    return out


class BM25Scorer:
    kind = "bm25"

    def __init__(self, chunk=0):
        self.chunk = chunk

    def score_tokens(self, sample, tgt_off):
        segs = segments(sample["context"], tgt_off, self.chunk)
        return broadcast(bm25(question_text(sample), segment_texts(sample["context"], tgt_off, segs)), segs,
                         len(tgt_off))


EMBEDDERS = {  # name: (repo, trust_remote_code, query prompt, document prompt, max tokens)
    "lfm": ("LiquidAI/LFM2.5-Embedding-350M", True, "query: ", "document: ", 512),
    "bgem3": ("BAAI/bge-m3", False, "", "", 8192),
}


class EmbedScorer:
    """Cosine of first-token (CLS) embeddings, L2-normalized, of the question and each segment."""
    kind = "emb"

    def __init__(self, model, tok, qp, dp, max_len, chunk=0, batch=128):
        self.model, self.tok, self.qp, self.dp, self.max_len = model, tok, qp, dp, max_len
        self.chunk, self.batch = chunk, batch
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def embed(self, texts):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for b in range(0, len(order), self.batch):
            idx = order[b: b + self.batch]
            enc = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=self.max_len,
                           return_tensors="pt").to(self.device)
            with torch.autocast(self.device.type, dtype=amp_dtype(self.device), enabled=self.device.type == "cuda"):
                h = self.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
            e = torch.nn.functional.normalize(h[:, 0].float(), dim=-1).cpu()
            for j, i in enumerate(idx):
                out[i] = e[j]
        return torch.stack(out) if out else torch.zeros(0, 1)

    def score_tokens(self, sample, tgt_off):
        segs = segments(sample["context"], tgt_off, self.chunk)
        docs = [self.dp + t for t in segment_texts(sample["context"], tgt_off, segs)]
        q = self.embed([self.qp + question_text(sample)])
        d = self.embed(docs)
        return broadcast((d @ q[0]).numpy(), segs, len(tgt_off))


def load_embedder(name, chunk=0, device="cpu"):
    from transformers import AutoTokenizer
    repo, trc, qp, dp, max_len = EMBEDDERS.get(name, (name, False, "", "", 512))
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=trc)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = pretrained_encoder(repo, trc, mlm_fallback=False).to(device).eval()
    return EmbedScorer(model, tok, qp, dp, max_len, chunk)


def load(spec, device="cpu"):
    parts = spec.split(":")
    if parts[0] == "bm25":
        return BM25Scorer(int(parts[1]) if len(parts) > 1 else 0)
    if parts[0] == "emb":
        # emb:<model>[:<chunk>] (an HF id contains '/', never ':')
        return load_embedder(parts[1], int(parts[2]) if len(parts) > 2 else 0, device)
    if parts[0] == "xprovence":
        window = int(parts[1]) if len(parts) > 1 and parts[1] else 2048
        return load_xprovence(":".join(parts[2:]) or XPROVENCE, window, device)
    if parts[0] == "enc":
        # enc:<dir>[:<window>[:<stage-1 window>]] (the dir may not contain ':'; an empty field keeps the trained one)
        num = lambda i: int(parts[i]) if len(parts) > i and parts[i] else None  # noqa: E731
        return load_encoder(parts[1], num(2), device, window1=num(3))
    raise ValueError(f"unknown scorer spec {spec!r}")


# ------------------------------------------------------------------------- batched scoring, several requests at once --
def run_windows(sc, jobs):
    """The encoder over the windows of several requests (jobs: [(inputs, where)]), packed into batches of sc.batch
    windows across requests. Returns each request's scores, concatenated over its windows."""
    flat = [(j, inp, w) for j, (inputs, where) in enumerate(jobs) for inp, w in zip(inputs, where)]
    pad = sc.tok.pad_token_id if sc.tok.pad_token_id is not None else 0
    out = [[] for _ in jobs]
    with torch.no_grad():
        for b in range(0, len(flat), sc.batch):
            chunk = flat[b: b + sc.batch]
            ids, mask = pad_batch([x[1] for x in chunk], pad)
            with torch.autocast(sc.device.type, dtype=amp_dtype(sc.device), enabled=sc.device.type == "cuda"):
                s = sc.model(ids.to(sc.device), mask.to(sc.device)).float().cpu().numpy()
            for i, (j, _, (lo, hi)) in enumerate(chunk):
                out[j].append(s[i, lo:hi])
    return [np.concatenate(o) if o else np.zeros(0, np.float32) for o in out]


def _plain(sc):
    return isinstance(sc, Scorer) and sc.kind == "enc" and sc.mass and not sc.normalize_q \
        and not getattr(sc.model, "sentx", False) and not getattr(sc.model, "relay", False)


def score_tokens_batch(sc, samples, tgt_offs):
    """score_tokens for several samples at once: each tokenizer runs once over all of them (parallel in its Rust
    core) and the encoder windows of all of them share GPU batches. Same scores as score_tokens one by one (up to
    the bf16 kernels' batch-size noise). Selectors other than a mass-trained encoder or a rerank of two: one by one."""
    rerank = isinstance(sc, RerankScorer)
    first = sc.stage1 if rerank else sc
    if not _plain(first) or (rerank and not _plain(sc.stage2)):
        return [sc.score_tokens(s, o) for s, o in zip(samples, tgt_offs)]
    ctxs = [s["context"] for s in samples]
    qs = [question_text(s) for s in samples]

    def stage(enc_sc, texts):
        enc = enc_sc.tok(texts, add_special_tokens=False, return_offsets_mapping=True)
        qid = enc_sc.tok(qs, add_special_tokens=False).input_ids
        wins = [windows_of(enc_sc.tok, q, i, o, enc_sc.window)
                for q, i, o in zip(qid, enc.input_ids, enc.offset_mapping)]
        return run_windows(enc_sc, [(w[0], w[1]) for w in wins]), [w[2] for w in wins]

    s1, off1 = stage(first, ctxs)
    if not rerank:
        return [transfer_mass(mass_of(s, first.absolute), o, t, len(c)).astype(np.float32)
                for s, o, t, c in zip(s1, off1, tgt_offs, ctxs)]
    pieces = [shortlist(c, o, s, sc.short_tokens) for c, o, s in zip(ctxs, off1, s1)]
    s2, off2 = stage(sc.stage2, ["".join(c[b:e] for b, e in p) for c, p in zip(ctxs, pieces)])
    off2 = [piece_offsets(o, p) for o, p in zip(off2, pieces)]
    out = []
    for c, t, a, oa, b, ob, p in zip(ctxs, tgt_offs, s1, off1, s2, off2, pieces):
        m1 = transfer_mass(np.exp(a - a.max()), oa, t, len(c)) if len(a) else np.zeros(len(t))
        m2 = transfer_mass(mass_of(b, sc.stage2.absolute), ob, t, len(c)) if len(b) else np.zeros(len(t))
        out.append(np.where(inside(t, p), m2, 1e-20 * m1).astype(np.float32))
    return out
