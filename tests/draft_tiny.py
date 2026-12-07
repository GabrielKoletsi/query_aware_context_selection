"""draft_<name> policies on tiny random models: a draft identical to the main model records the main model's prompt
mass and, from the same stats, selects exactly what oracle_sum (all layers) and from_layer:L (layer L) select; a draft
of another depth runs end to end, with its mass saved next to the main model's.

    python tests/draft_tiny.py
"""
import glob
import json
import os
import sys
import tempfile

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_test import DEVICE, tiny_runner  # noqa: E402

from qkvsel import data, model as qmodel, oracle, selection  # noqa: E402


def main():
    tmp = tempfile.mkdtemp()
    data.DATA = tmp
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    data.build_ruler(tok, [2048], 4, 0, haystack="noise", tasks=["vartrack"])
    main_r = tiny_runner()          # attention layers [3, 7]
    big_r = tiny_runner(layers=12)  # attention layers [3, 7, 11], other weights
    assert big_r.attn_layers == [3, 7, 11]
    runners = {"main": main_r, "same": main_r, "deep": big_r}
    qmodel.load = lambda model_id=qmodel.MODEL_ID, *a, **k: runners[model_id]

    out = os.path.join(tmp, "run")
    sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", out, "--device", DEVICE,
                "--model", "main", "--window", "1", "--no_stats", "--save_mass", "--head_mass", "--no_gold",
                "--budgets", "128", "512", "--drafts", "self=same", "deep=deep", "--policies", "oracle_sum:g16",
                "draft_self:g16", "from_layer:3:g16", "draft_self:3:g16", "draft_deep:g16", "draft_deep:11:s4"]
    oracle.main()
    lines = [json.loads(x) for p in glob.glob(os.path.join(out, "shard*.jsonl")) for x in open(p)]
    by = {(x["id"], x["policy"], x["budget"]): x for x in lines}
    ids = sorted({x["id"] for x in lines})
    assert len(ids) == 4
    for i in ids:
        full = by[i, "full", None]
        for n in ("self", "deep"):
            assert f"draft_{n}_score" in full and f"draft_{n}_pred" in full, full.keys()
        assert all(f"draft_{n}_score" in by[i, p, b] for n in ("self", "deep")
                   for p in ("draft_deep:g16",) for b in (128, 512))
        for b in (128, 512):
            # draft_self:3 selects as from_layer:3 does, but in every layer (from_layer:3 leaves layer 3 full)
            assert by[i, "draft_self:3:g16", b]["attended"] < by[i, "from_layer:3:g16", b]["attended"]
            for p in ("draft_deep:g16", "draft_deep:11:s4"):
                assert by[i, p, b]["attended"] < 1.0
    # the keep sets themselves: draft_self == oracle_sum, draft_self:3 == from_layer:3 on layer 7
    z = np.load(os.path.join(out, "mass", f"{ids[0]}.npz"))
    assert z["draft_deep"].shape[:2] == (3, 4) and list(z["draft_deep_layers"]) == [3, 7, 11], z["draft_deep"].shape
    assert z["draft_self"].shape == z["mass"].shape
    # the draft records the prompt rows only: the main model's mass over its prompt pass
    import torch
    from qkvsel.selection import CTL
    sample = [x for x in data.load_samples(glob.glob(os.path.join(tmp, "ruler_vartrack_*.jsonl"))) if x["id"] == ids[0]][0]
    ctx_ids, q_ids = main_r.encode(sample)
    cache = main_r.prefill(ctx_ids)
    CTL.start(len(ctx_ids), 1)
    CTL.set_keep({})
    CTL.record = True
    main_r.forward(cache, q_ids)
    CTL.record = False
    ref = np.stack([CTL.stats[l]["mass"].cpu().numpy() for l in main_r.attn_layers])
    assert np.allclose(z["draft_self"].astype(np.float32), ref, rtol=1e-2, atol=1e-4)
    m = torch.from_numpy(z["mass"].astype(np.float32))
    stats = {l: {"mass": m[i]} for i, l in enumerate(main_r.attn_layers)}
    norm = {l: (m[i].sum(0) / m[i].sum())[None] for i, l in enumerate(main_r.attn_layers)}
    for l in main_r.attn_layers:
        stats[3][f"draft_self@{l}"] = norm[l]
    stats[3]["draft_self"] = sum(norm.values())
    kw = dict(stats=stats, attn_layers=main_r.attn_layers, n_kv=main_r.n_kv, budget=128, window=1)
    a, b = selection.build_keep("draft_self:g16", **kw), selection.build_keep("oracle_sum:g16", **kw)
    assert all(torch.equal(a[l], b[l]) for l in main_r.attn_layers)
    a, b = selection.build_keep("draft_self:3:g16", **kw), selection.build_keep("from_layer:3:g16", **kw)
    assert set(a) == {3, 7} and set(b) == {7} and torch.equal(a[7], b[7])
    try:
        selection.build_keep("draft_none:g16", **kw)
        raise AssertionError("missing draft accepted")
    except KeyError:
        pass
    print("draft_tiny OK")


if __name__ == "__main__":
    main()
