"""Checks on a tiny random Qwen3.5 (same layer pattern, real tokenizer; no weights download), on the GPU when there is
one (with flash-linear-attention installed, the DeltaNet layers only run on CUDA tensors), else on the CPU:

  1. prefill + qkvsel prompt pass reproduces one plain sdpa pass over context + prompt
  2. snapshot/restore gives identical logits on a rerun
  3. keeping every window == full; keeping a subset changes the output; a masked window gets no attention
  4. recorded window mass + mass on the prompt tokens = number of query rows, per head
  5. build_keep respects the budget and the forced windows
  6. a batch of keep sets gives the same logits and decodes as running them one at a time

    python tests/smoke_test.py
"""
import math

import torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from qkvsel import model as qmodel, selection
from qkvsel.selection import CTL

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# the fla kernels compute in tf32 and chunk the sequence differently for one pass vs prefill + continuation
TOL = 2e-2 if DEVICE == "cuda" else 1e-3


def tiny_runner(layers=8):
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    cfg = Qwen3_5TextConfig(
        vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=layers, num_attention_heads=4,
        num_key_value_heads=2, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32,
        linear_value_head_dim=32, full_attention_interval=4, max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                         "mrope_interleaved": True, "mrope_section": [3, 3, 2]})
    selection.register()
    m = Qwen3_5ForCausalLM(cfg).eval().to(DEVICE)
    m.config._attn_implementation = "sdpa"
    with torch.no_grad():  # random init leaves the zero-centered norms at 0; perturb so heads differ
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return qmodel.Runner(m, tok)


def plain_logits(runner, ids):
    runner.text.config._attn_implementation = "sdpa"
    with torch.no_grad():
        h = runner.text(input_ids=torch.tensor([ids], device=DEVICE)).last_hidden_state
    runner.text.config._attn_implementation = selection.NAME
    return runner.lm_head(h).float()[0]


def main():
    r = tiny_runner()
    assert r.attn_layers == [3, 7], r.attn_layers
    g = torch.Generator().manual_seed(1)
    ctx = torch.randint(100, 5000, (700,), generator=g).tolist()
    q = torch.randint(100, 5000, (40,), generator=g).tolist()
    W = 32

    ref = plain_logits(r, ctx + q)[-len(q):]
    cache = r.prefill(ctx)
    snap = qmodel.snapshot(cache)
    CTL.start(len(ctx), W)
    CTL.set_keep({})
    CTL.record = True
    out = r.forward(cache, q, logits_rows=len(q))[0]
    CTL.record = False
    err = (out - ref).abs().max().item()
    print(f"1. qkvsel vs plain sdpa ({DEVICE}): max |dlogit| = {err:.2e}")
    assert err < TOL

    stats = CTL.stats
    for l in r.attn_layers:
        m = stats[l]["mass"].sum(-1)
        assert torch.all(m <= len(q) + 1e-3) and torch.all(m > 0), m
    print(f"4. window mass per head (<= {len(q)} query rows): {stats[3]['mass'].sum(-1).tolist()}")

    qmodel.restore(cache, snap)
    out2 = r.forward(cache, q, logits_rows=len(q))[0]
    err = (out2 - out).abs().max().item()
    print(f"2. rerun after restore: max |dlogit| = {err:.2e}")
    assert err < 1e-4
    # decode a few tokens, restore, decode again: identical text
    qmodel.restore(cache, snap)
    a = r.greedy(cache, q, 8)
    qmodel.restore(cache, snap)
    b = r.greedy(cache, q, 8)
    assert a == b

    # a batch of rows with different keep sets == the same keep sets one at a time
    nw = CTL.n_windows
    gk = torch.Generator().manual_seed(2)
    keeps = [{}, {7: torch.rand(1, nw, generator=gk) < 0.3},
             {3: torch.rand(2, nw, generator=gk) < 0.5, 7: torch.rand(1, nw, generator=gk) < 0.2}]
    keeps = [{l: kw.to(DEVICE) for l, kw in k.items()} for k in keeps]
    single = []
    for k in keeps:
        qmodel.restore(cache, snap)
        CTL.set_keep(k)
        lg = r.forward(cache, q, logits_rows=len(q))[0]
        qmodel.restore(cache, snap)
        single.append((lg, r.greedy(cache, q[:5], 6)[0]))
    qmodel.restore(cache, snap, len(keeps))
    CTL.set_keep(keeps)
    lb = r.forward(cache, [q] * len(keeps), logits_rows=len(q))
    qmodel.restore(cache, snap, len(keeps))
    gb = r.greedy(cache, q[:5], 6, len(keeps))
    err = max((lb[i] - single[i][0]).abs().max().item() for i in range(len(keeps)))
    print(f"6. batch of {len(keeps)} keep sets vs one at a time: max |dlogit| = {err:.2e}, greedy {gb}")
    assert err < 1e-4 and gb == [x[1] for x in single], (err, gb, [x[1] for x in single])
    CTL.set_keep({})

    nw = CTL.n_windows
    qmodel.restore(cache, snap)
    CTL.set_keep({l: torch.ones(1, nw, dtype=torch.bool) for l in r.attn_layers})
    out3 = r.forward(cache, q, logits_rows=len(q))[0]
    assert (out3 - out).abs().max().item() < 1e-4
    keep = selection.build_keep("oracle_layer", stats, r.attn_layers, r.n_kv, 6 * W, W, 1, 1)
    for l, kw in keep.items():
        assert kw.sum().item() == 6 and kw[0, 0] and kw[0, -1]
    qmodel.restore(cache, snap)
    CTL.set_keep(keep)
    CTL.record = True
    CTL.stats = {}
    out4 = r.forward(cache, q, logits_rows=len(q))[0]
    CTL.record = False
    d = (out4 - out).abs().max().item()
    print(f"3. all windows kept == full; 6 of {nw} windows kept: max |dlogit| = {d:.2e}")
    assert d > 1e-4
    # the recorded stats are pre-mask (full softmax), so check the mask with a direct call instead
    assert all(f"mass_t{t:g}" in stats[3] for t in CTL.temps)
    for policy in ["oracle_layer:max:ph", "oracle_sum", "from_layer:3", "from_layer:3:mean", "from_layer:3:t0.5",
                   "from_layer:3:gmean", "from_layer:3:s2:r3", "from_layer:3:max:s0:r0", "random", "recent"]:
        kp = selection.build_keep(policy, stats, r.attn_layers, r.n_kv, 8 * W, W, 1, 1)
        o = selection.parse_policy(policy)
        s0 = 1 if o["sink"] is None else o["sink"]
        r0 = 1 if o["recent"] is None else o["recent"]
        for l, kw in kp.items():
            assert (kw.sum(-1) == 8).all() and kw[:, :s0].all() and kw[:, nw - r0:].all(), (policy, kw)
        if policy.startswith("from_layer"):
            assert list(kp) == [7]
        frac = selection.attended_fraction(kp, r.attn_layers, nw, W, len(ctx))
        print(f"5. {policy:24s} layers {list(kp)} attended fraction {frac:.3f}")

    kp = selection.build_keep("from_layer:3:w64:s1:r1", stats, r.attn_layers, r.n_kv, 8 * W, W)[7]
    k0 = selection.build_keep("random", stats, r.attn_layers, r.n_kv, 8 * W, W)[3]
    assert k0.sum() == 8  # nothing forced by default
    pairs = kp[0, : nw - nw % 2].view(-1, 2)
    assert (pairs[:, 0] == pairs[:, 1]).all() and kp.sum() <= 8 and kp[0, :2].all(), kp
    print(f"5. from_layer:3:w64 keeps whole 64-token windows: {kp.sum().item()} of {nw} windows")

    # a hidden window must get zero attention: query one layer's attention directly
    attn = r.text.layers[3].self_attn
    qmodel.restore(cache, snap)
    kw = torch.zeros(1, nw, dtype=torch.bool)
    kw[0, [0, 5, nw - 1]] = True
    CTL.set_keep({3: kw})
    captured = {}
    orig = selection.qkvsel_attention

    def spy(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw2):
        o, _ = orig(module, query, key, value, attention_mask, scaling, dropout, **kw2)
        if module.layer_idx == 3:
            kc, vc = CTL.ctx_kv[3]
            v = torch.zeros_like(vc)
            v[:, :, W * 2: W * 3] = 1e3  # a hidden window: any attention to it would blow up the output
            CTL.ctx_kv[3] = (kc, v)
            captured["hidden"], _ = orig(module, query, key, torch.zeros_like(value), attention_mask, scaling,
                                         dropout, **kw2)
            CTL.ctx_kv[3] = (kc, vc)
        return o, None

    selection.AttentionInterface.register(selection.NAME, spy)
    r.forward(cache, q)
    selection.register()
    assert captured["hidden"].abs().max().item() < 50, captured["hidden"].abs().max()
    print("3b. hidden window gets no attention")
    CTL.set_keep({})

    # contribution gradients (gold_grad) against central finite differences of the gold log-prob
    gold = [5, 17, 99, 3]
    qmodel.restore(cache, snap)
    lp0, grad = r.gold_grad(cache, q, gold)
    assert grad.shape == (len(r.attn_layers), len(ctx)) and grad.abs().sum() > 0
    eps = 1e-3
    for li, layer in enumerate(r.attn_layers):
        for t in grad[li].abs().topk(3).indices.tolist() + [len(ctx) // 2]:
            lps = []
            for sign in (1, -1):
                e = torch.zeros(len(ctx), device=grad.device)
                e[t] = sign * eps
                CTL.grad_bias = {layer: e}
                qmodel.restore(cache, snap)
                lps.append(r.gold_logprob(cache, q, gold)[0])
            CTL.grad_bias = {}
            fd = (lps[0] - lps[1]) / (2 * eps)
            assert abs(fd - grad[li, t].item()) < 1e-3 * max(1.0, abs(fd)), (layer, t, fd, grad[li, t].item())
    qmodel.restore(cache, snap)
    assert abs(r.gold_logprob(cache, q, gold)[0] - lp0) < 1e-5  # the gradient pass leaves no bias behind
    stats = {l: {**CTL.stats.get(l, {}), "mass": torch.ones(1, nw),
                 "contrib": selection._pool(grad[i], W, 0.0).sum(-1)[None]} for i, l in enumerate(r.attn_layers)}
    kp = selection.build_keep("contrib", stats, r.attn_layers, r.n_kv, 4 * W, W)
    tot = sum(stats[l]["contrib"] for l in r.attn_layers)[0]
    assert set(kp) == set(r.attn_layers) and (kp[3][0] == (tot >= tot.topk(4).values[-1])).all()
    assert selection.build_keep("contrib:abs:g16", stats, r.attn_layers, r.n_kv, 4 * W, W)[3].sum() == 4
    print(f"7. contribution gradient matches finite differences; top window {tot.argmax().item()} of {nw}")

    # integrated gradients: attributions sum to L(full) - L(context hidden from the attention layers)
    from qkvsel.oracle import contrib_grads
    ig = contrib_grads(r, cache, snap, q, gold, ig_steps=64)
    CTL.grad_bias = {l: torch.full((len(ctx),), -(math.log(len(ctx)) + 8)) for l in r.attn_layers}
    qmodel.restore(cache, snap)
    lp_none = r.gold_logprob(cache, q, gold)[0]
    CTL.grad_bias = {}
    gap = lp0 - lp_none
    assert abs(ig.sum().item() - gap) < 0.05 * abs(gap) + 1e-4, (ig.sum().item(), gap)
    print(f"8. integrated gradients sum {ig.sum().item():.4f} vs L(full) - L(no context) {gap:.4f}")
    print("all smoke checks passed")


if __name__ == "__main__":
    main()
