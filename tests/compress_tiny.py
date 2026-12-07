"""--compress (the whole model reads only the selected tokens) and layerwise[:pc<r>] (each layer selects with its own
query of the pass, exact or low-rank keys) on the tiny random model.

    python tests/compress_tiny.py
"""
import glob
import json
import os
import sys
import tempfile

import torch
from transformers import AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_test import DEVICE, tiny_runner  # noqa: E402

from qkvsel import data, model as qmodel, oracle, selection  # noqa: E402
from qkvsel.selection import CTL  # noqa: E402


def plain_last_logits(runner, ids, positions):
    """The model on ids at the given positions, plain sdpa (no split context): logits of the last position."""
    CTL.active = False
    with torch.no_grad():
        h = runner.text(input_ids=torch.tensor([ids], device=DEVICE), past_key_values=DynamicCache(
            config=runner.text.config), use_cache=True, position_ids=torch.tensor([positions], device=DEVICE))
    return runner.lm_head(h.last_hidden_state[:, -1]).float()[0]


def split_last_logits(runner, sub, positions, end, q_ids):
    cache = runner.prefill(sub, positions=positions, end=end)
    CTL.start(len(sub), 1)
    CTL.set_keep({})
    return runner.forward(cache, q_ids)[0, -1]


def main():
    tmp = tempfile.mkdtemp()
    data.DATA = tmp
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    data.build_ruler(tok, [2048], 3, 0, haystack="noise", tasks=["vartrack"])
    runner = tiny_runner()
    qmodel.load = lambda *a, **k: runner
    sample = data.load_samples(glob.glob(os.path.join(tmp, "ruler_vartrack_*.jsonl")))[0]
    ctx_ids, q_ids = runner.encode(sample)
    n = len(ctx_ids)

    # 1. the split prefill with explicit positions = a plain run of the same tokens at those positions
    g = torch.Generator().manual_seed(0)
    idx = sorted(torch.randperm(n, generator=g)[:300].tolist())
    sub = [ctx_ids[i] for i in idx]
    a = split_last_logits(runner, sub, idx, n, q_ids)
    b = plain_last_logits(runner, sub + q_ids, idx + list(range(n, n + len(q_ids))))
    assert torch.allclose(a, b, atol=2e-3, rtol=1e-3), (a - b).abs().max()
    a = split_last_logits(runner, sub, None, None, q_ids)
    b = plain_last_logits(runner, sub + q_ids, list(range(len(sub) + len(q_ids))))
    assert torch.allclose(a, b, atol=2e-3, rtol=1e-3), (a - b).abs().max()
    # every token kept, original positions = the ordinary full run
    cache = runner.prefill(ctx_ids)
    snap = qmodel.snapshot(cache)
    CTL.start(n, 1)
    CTL.set_keep({})
    full = oracle.run_query(runner, cache, snap, sample, q_ids, ref="x")[0]
    comp = oracle.compressed_run(runner, sample, ctx_ids, q_ids, list(range(n)), "orig", "x")
    assert comp["pred"] == full["pred"] and abs(comp["gold_logprob"] - full["gold_logprob"]) < 1e-3, (comp, full)

    # 2. layer_scores at full rank = exact
    q = torch.randn(4, 5, 64, generator=g).to(DEVICE)
    k = torch.randn(2, n, 64, generator=g).to(DEVICE)
    CTL.start(n, 1)
    e, p = selection.layer_scores(3, q, k, 0.125), selection.layer_scores(3, q, k, 0.125, rank=64)
    assert torch.allclose(e, p, rtol=1e-3, atol=1e-5), (e - p).abs().max()
    low = selection.layer_scores(3, q, k, 0.125, rank=8)
    assert abs(float(low.sum()) - 4 * 5) < 1e-3 and not torch.allclose(low, e)  # still a distribution per row

    # 3. the oracle end to end
    out = os.path.join(tmp, "run")
    pols = ["oracle_sum:g16", "from_layer:3:g16", "layerwise:g16", "layerwise:pc64:g16", "layerwise:pc8:g16:s4"]
    sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", out, "--device", DEVICE,
                "--window", "1", "--no_stats", "--budgets", "128", "512", "--compress", "orig", "renum",
                "--policies", *pols]
    oracle.main()
    lines = [json.loads(x) for p in glob.glob(os.path.join(out, "shard*.jsonl")) for x in open(p)]
    by = {(x["id"], x["policy"], x["budget"]): x for x in lines}
    ids = sorted({x["id"] for x in lines})
    assert len(ids) == 3
    for i in ids:
        ctx = by[i, "full", None]["ctx_tokens"]
        for b in (128, 512):
            for p in pols:
                for m in ("", "@orig", "@renum"):
                    assert (i, p + m, b) in by, (i, p + m, b)
            # layerwise keeps exactly the budget in every layer
            for p in ("layerwise:g16", "layerwise:pc64:g16", "layerwise:pc8:g16:s4"):
                assert abs(by[i, p, b]["attended"] - b / ctx) < 1e-6, (p, by[i, p, b]["attended"], b / ctx)
                assert abs(by[i, p + "@orig", b]["attended"] - b / ctx) < 1e-6
            # full-rank PCA = exact keys
            assert by[i, "layerwise:pc64:g16", b]["pred"] == by[i, "layerwise:g16", b]["pred"]
            assert abs(by[i, "layerwise:pc64:g16", b]["gold_logprob"] - by[i, "layerwise:g16", b]["gold_logprob"]) \
                < 1e-3
            # from_layer:3 keeps the budget in layer 7 only: the compressed run reads those tokens
            assert abs(by[i, "from_layer:3:g16@orig", b]["attended"] - b / ctx) < 1e-6
    # rows with fixed keep sets are unchanged by layerwise rows in the same batch
    out2 = os.path.join(tmp, "run2")
    sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", out2, "--device", DEVICE,
                "--window", "1", "--no_stats", "--budgets", "128", "512", "--policies", "oracle_sum:g16"]
    oracle.main()
    for x in (json.loads(x) for p in glob.glob(os.path.join(out2, "shard*.jsonl")) for x in open(p)):
        if x["policy"] == "oracle_sum:g16":
            y = by[x["id"], x["policy"], x["budget"]]
            assert x["pred"] == y["pred"] and abs(x["gold_logprob"] - y["gold_logprob"]) < 1e-3, (x, y)
    try:
        selection.build_keep("layerwise:g16", {3: {"mass": torch.ones(1, 10)}}, [3], 1, 4, 1)
        raise AssertionError("build_keep accepted layerwise")
    except ValueError:
        pass
    print("compress_tiny OK")


if __name__ == "__main__":
    main()
