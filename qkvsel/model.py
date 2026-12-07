"""Qwen3.5 loading and the passes of one sample: context prefill, prompt pass, greedy decode.

One sample = a context (cached once) and a query (prompt + answer prefix). After the prefill the context K/V of each
attention layer moves to selection.CTL.ctx_kv (one copy, batch 1) and the cache keeps only the tokens after it
(ContextSplitLayer). The DeltaNet conv/recurrent states are snapshotted, so the query can be rerun from the same state,
and a batch of B queries (one per selection policy) runs as B rows that share the context: restore() drops the tail
and gives each row its own copy of the DeltaNet states.
"""
import math

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer, LinearAttentionCacheLayerMixin

from qkvsel import selection
from qkvsel.selection import CTL

MODEL_ID = "Qwen/Qwen3.5-4B"
USER = "<|im_start|>user\n"
ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"  # chat template with enable_thinking=False


def default_dtype(device):
    if str(device).startswith("cuda"):
        # is_bf16_supported() is also true on V100 (emulated, slow); native bf16 starts at compute capability 8 (A100)
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float32


def load(model_id=MODEL_ID, device="cuda", dtype=None):
    from transformers import AutoModelForImageTextToText
    selection.register()
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=dtype or default_dtype(device), attn_implementation="sdpa").to(device).eval()
    return Runner(model, AutoTokenizer.from_pretrained(model_id))


class ContextSplitLayer(DynamicLayer):
    """Attention-layer cache after the prefill: holds only the tokens after the context (prompt, generated), one row per
    batch entry; the context K/V is in CTL.ctx_kv. Positions and mask sizes still count the context."""

    def __init__(self, ctx_len, offset=0):
        super().__init__()
        self.ctx_len, self.offset = ctx_len, offset

    def get_seq_length(self):
        return self.ctx_len + self.offset + super().get_seq_length()

    def clear_tail(self):
        self.keys = self.values = None
        self.is_initialized = False


class PreallocLayer(DynamicLayer):
    """Attention-layer cache for the deployable path (CTL.fast): the context K/V this layer keeps (all of it, or the
    selected tokens, already rotated at their original positions), then the tail, in one buffer allocated up front and
    written in place (DynamicLayer concatenates, copying the whole cache at every decode step). Positions still count
    the full context: get_seq_length is the original context length plus the tail."""

    def __init__(self, keys, values, extra, ctx_len):
        super().__init__()
        b, h, n, d = keys.shape
        self.buf_k = keys.new_empty(b, h, n + extra, d)
        self.buf_v = values.new_empty(b, h, n + extra, values.shape[-1])
        self.buf_k[:, :, :n] = keys
        self.buf_v[:, :, :n] = values
        self.n, self.offset = n, ctx_len - n
        self.dtype, self.device, self.is_initialized = keys.dtype, keys.device, True
        self.keys, self.values = self.buf_k[:, :, :n], self.buf_v[:, :, :n]

    def update(self, key_states, value_states, *args, **kwargs):
        m = key_states.shape[2]
        assert self.n + m <= self.buf_k.shape[2], "PreallocLayer is full"
        self.buf_k[:, :, self.n: self.n + m] = key_states
        self.buf_v[:, :, self.n: self.n + m] = value_states
        self.n += m
        self.keys, self.values = self.buf_k[:, :, : self.n], self.buf_v[:, :, : self.n]
        return self.keys, self.values

    def get_seq_length(self):
        return self.n + self.offset


class Runner:
    def __init__(self, model, tokenizer):
        self.model, self.tok = model, tokenizer
        base = model.model
        self.text = base.language_model if hasattr(base, "language_model") else base
        self.text.config._attn_implementation = selection.NAME
        self.lm_head = model.lm_head
        cfg = self.text.config
        self.attn_layers = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
        self.n_kv = cfg.num_key_value_heads
        self.n_heads = cfg.num_attention_heads
        self.device = next(model.parameters()).device
        for p in model.parameters():  # inference only; gold_grad differentiates w.r.t. attention biases, not weights
            p.requires_grad_(False)
        self.stop_ids = {i for i in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")) if i is not None}

    def encode(self, sample):
        ctx = self.tok(USER + sample["context"], add_special_tokens=False).input_ids
        query = self.tok(sample["query"] + ASSISTANT + sample["answer_prefix"], add_special_tokens=False).input_ids
        return ctx, query

    @torch.no_grad()
    def prefill(self, ctx_ids, positions=None, end=None):
        """positions: the context tokens' position ids (default 0..n-1; a selected subset can keep its original ones,
        with gaps), and end: the position after the context, where the prompt starts (default: last position + 1)."""
        CTL.active = False
        CTL.ctx_kv = {}  # frees the previous sample's context first
        cache = DynamicCache(config=self.text.config)
        pos = None if positions is None else torch.as_tensor(positions, device=self.device)[None]
        self.text(input_ids=torch.tensor([ctx_ids], device=self.device), past_key_values=cache, use_cache=True,
                  position_ids=pos)
        n = len(ctx_ids)
        offset = 0 if positions is None and end is None else \
            (end if end is not None else int(positions[-1]) + 1) - n
        for i in self.attn_layers:
            layer = cache.layers[i]
            assert type(layer) is DynamicLayer, type(layer)
            CTL.ctx_kv[i] = (layer.keys, layer.values)
            cache.layers[i] = ContextSplitLayer(layer.keys.shape[-2], offset)
        CTL.active = True
        return cache

    @torch.no_grad()
    def forward(self, cache, ids, logits_rows=1):
        """ids: one token list (batch 1) or [B, n]. Returns the logits of the last logits_rows positions, [B, rows, V]."""
        ids = torch.as_tensor(ids, device=self.device)
        if ids.dim() == 1:
            ids = ids[None]
        h = self.text(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state
        return self.lm_head(h[:, -logits_rows:]).float()

    def greedy(self, cache, prompt_ids, max_new, batch=1, temperature=0.0, generator=None):
        """Greedy decode of `batch` rows (one per keep set in CTL) from the same prompt; returns one string per row.
        A row that has stopped keeps being fed tokens until all rows stop; rows never interact, so that is harmless.
        Window stats are only recorded during the prompt pass. temperature > 0: sample instead (generator: a
        torch.Generator on the model's device, for reproducible samples)."""
        logits = self.forward(cache, [prompt_ids] * batch)
        CTL.record = False
        out = [[] for _ in range(batch)]
        done = [False] * batch
        for step in range(max_new):
            if temperature > 0:
                probs = torch.softmax(logits[:, -1] / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=generator).squeeze(-1).tolist()
            else:
                nxt = logits[:, -1].argmax(-1).tolist()
            for i, t in enumerate(nxt):
                if not done[i]:
                    if t in self.stop_ids:
                        done[i] = True
                    else:
                        out[i].append(t)
            if all(done) or step == max_new - 1:
                break
            logits = self.forward(cache, [[t] for t in nxt])
        return [self.tok.decode(o) for o in out]

    def gold_logprob(self, cache, prompt_ids, gold_ids, batch=1):
        """Mean log-probability of the gold answer tokens, teacher forced; one value per row."""
        logits = self.forward(cache, [prompt_ids + gold_ids] * batch, logits_rows=len(gold_ids) + 1)
        gold = torch.tensor(gold_ids, device=logits.device)[None, :, None].expand(batch, -1, 1)
        lp = F.log_softmax(logits[:, :-1], dim=-1).gather(2, gold)
        return lp.mean(dim=(1, 2)).tolist()

    def gold_grad(self, cache, prompt_ids, gold_ids, alpha=1.0):
        """Contribution of every context token to the answer: the gradient of the mean gold log-prob (teacher forced,
        batch 1) w.r.t. a bias b_t added to context token t's attention logits, per attention layer, at b = 0 (full
        attention, or the current keep sets). Returns (log-prob, [n_attn_layers, ctx_len] float32).
        d/db_t = sum over heads and rows of p_t * (v_t - o) . dL/do: attention times what that token's value does for
        the answer, so a token that is read but useless scores ~0 and a distractor that is read scores < 0.
        alpha < 1: the gradient with every context token's attention weight scaled by alpha (bias log(alpha)), for
        integrated gradients."""
        b0 = math.log(alpha)
        CTL.grad_bias = {l: torch.full((CTL.ctx_len,), b0, device=self.device, requires_grad=True)
                         for l in self.attn_layers}
        # the DeltaNet cache copies its new recurrent state in place into the tensor the forward read as the initial
        # state, which autograd saved; assign instead for this pass (the cache is restored right after anyway)
        linear = [layer for layer in cache.layers if isinstance(layer, LinearAttentionCacheLayerMixin)]
        for layer in linear:
            def assign(recurrent_states, state_idx=0, _layer=layer, **kwargs):
                _layer.recurrent_states[state_idx] = recurrent_states
                return recurrent_states
            layer.update_recurrent_state = assign
        try:
            with torch.enable_grad():
                ids = torch.tensor([prompt_ids + gold_ids], device=self.device)
                h = self.text(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state
                logits = self.lm_head(h[:, -len(gold_ids) - 1:-1]).float()
                gold = torch.tensor(gold_ids, device=logits.device)[None, :, None]
                lp = F.log_softmax(logits, dim=-1).gather(2, gold).mean()
                grads = torch.autograd.grad(lp, [CTL.grad_bias[l] for l in self.attn_layers])
        finally:
            CTL.grad_bias = {}
            for layer in linear:
                del layer.update_recurrent_state  # back to the class method
        return lp.item(), torch.stack(grads).float()

    def compact(self, cache, keep, window, extra, layers=None):
        """Deployable cache (batch 1): each attention layer in `layers` (default: all) becomes a PreallocLayer holding
        only the context tokens `keep` gives it ({layer: bool [Hs, n_windows]}, Hs 1 or n_kv; a layer it leaves out
        keeps the whole context), with room for `extra` more tokens; CTL.fast routes attention to one sdpa call. Call
        after restore(cache, snap) and undo with uncompact. Returns the bytes of context K/V kept in those layers."""
        kept = 0
        for i in self.attn_layers if layers is None else layers:
            k, v = CTL.ctx_kv[i]
            if i in keep:
                tok = keep[i].to(k.device).repeat_interleave(window, dim=-1)[:, : CTL.ctx_len]
                if tok.shape[0] == 1:
                    idx = tok[0].nonzero().squeeze(-1)
                    k, v = k[:, :, idx], v[:, :, idx]
                else:  # per KV head: the same count in every head (top-k per head)
                    counts = tok.sum(-1)
                    assert bool((counts == counts[0]).all()), "per-head keep sets of different sizes"
                    idx = tok.nonzero()[:, 1].view(tok.shape[0], -1)[None, :, :, None]
                    k = k.gather(2, idx.expand(1, -1, -1, k.shape[-1]))
                    v = v.gather(2, idx.expand(1, -1, -1, v.shape[-1]))
            kept += k.numel() * k.element_size() + v.numel() * v.element_size()
            cache.layers[i] = PreallocLayer(k, v, extra, CTL.ctx_len)
        CTL.fast = True
        return kept

    def uncompact(self, cache):
        for i in self.attn_layers:
            cache.layers[i] = ContextSplitLayer(CTL.ctx_len)
        CTL.fast = False

    def choice_logprobs(self, cache, prompt_ids, choice_ids, batch=1):
        """Log-probabilities over the answer letters, renormalized over the choices; one list per row."""
        logits = self.forward(cache, [prompt_ids] * batch)
        CTL.record = False
        return F.log_softmax(logits[:, -1, choice_ids], dim=-1).tolist()


def snapshot(cache):
    """DeltaNet conv/recurrent states after the context (attention layers need nothing: their context is in CTL)."""
    snap = []
    for layer in cache.layers:
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            snap.append(({i: s.clone() for i, s in layer.conv_states.items() if s is not None},
                         {i: s.clone() for i, s in layer.recurrent_states.items() if s is not None}))
        else:
            assert isinstance(layer, ContextSplitLayer), type(layer)
            snap.append(None)
    return snap


def restore(cache, snap, batch=1):
    """Back to the end of the context, as `batch` identical rows."""
    for layer, s in zip(cache.layers, snap):
        if s is None:
            layer.clear_tail()
        else:
            # the layer updates its states in place (copy_), so every row gets a fresh copy
            for i, t in s[0].items():
                layer.conv_states[i] = t.expand(batch, *t.shape[1:]).clone()
            for i, t in s[1].items():
                layer.recurrent_states[i] = t.expand(batch, *t.shape[1:]).clone()
