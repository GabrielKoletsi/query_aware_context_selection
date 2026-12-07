"""The learned-selector pipeline on the tiny random model: training data builder (HotpotQA train, faked), oracle record
run with the targets and features, train_selector on every target, and the learned_<name> policies in the oracle.

    python tests/selector_tiny.py
"""
import json
import os
import sys
import tempfile

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_test import DEVICE, tiny_runner  # noqa: E402

from qkvsel import data, hotpot_spans, model as qmodel, oracle, selector, train_selector  # noqa: E402


def main():
    tmp = tempfile.mkdtemp()
    data.DATA = tmp
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)

    # the train-split builder, on fake HotpotQA items
    fake = [{"question": f"Who wrote book {i}?", "answer": f"Author{i}",
             "paras": [(f"Title {i}-{j}", f"Paragraph {j} of item {i}. " * 20) for j in range(10)]} for i in range(30)]
    real = data.load_hotpot
    data.load_hotpot = lambda spec=data.HOTPOT: fake
    data.build_hotpot_train(tok, [2048], 3, 0, pool_items=20)
    data.load_hotpot = real
    with open(os.path.join(tmp, "train_qa_hotpot_2048.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    assert [r["id"] for r in rows] == [f"train-qa_hotpot-2048-{i}" for i in range(3)], [r["id"] for r in rows]
    assert all(r["split"] == "train" and r["task"] == "qa_hotpot" and r["ctx_tokens"] <= 2048 for r in rows)
    os.remove(os.path.join(tmp, "train_qa_hotpot_2048.jsonl"))

    # record run on vartrack (its chain lines stand in for supporting facts)
    data.build_ruler(tok, [2048], 12, 0, haystack="noise", tasks=["vartrack"])
    spans = os.path.join(tmp, "spans.json")
    sys.argv = ["hotpot_spans", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", spans]
    hotpot_spans.main()
    runner = tiny_runner()
    qmodel.load = lambda *a, **k: runner
    rec = os.path.join(tmp, "rec")
    sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", rec, "--device", DEVICE,
                "--window", "1", "--no_stats", "--save_mass", "--head_mass", "--save_contrib", "--spans", spans,
                "--record_only", "--ig_steps", "2", "--policies", "contrib_ig", "contrib_ig_self"]
    oracle.main()
    z = np.load(os.path.join(rec, "contrib", sorted(os.listdir(os.path.join(rec, "contrib")))[0]))
    assert {"contrib_ig", "contrib_ig_self", "span_gold_sp", "full_right"} <= set(z.files), z.files
    assert int(z["span_gold_sp"].sum()) > 0

    sels = {}
    for t in train_selector.TARGETS:
        out = os.path.join(tmp, "sel", f"{t}.pt")
        sys.argv = ["train_selector", rec, "--target", t, "--out", out, "--epochs", "1", "--holdout", "3",
                    "--device", DEVICE, "--ks", "64", "256"]
        train_selector.main()
        sels[t] = out
    out = os.path.join(tmp, "sel", "gold_sp_L3.pt")
    sys.argv = ["train_selector", rec, "--target", "gold_sp", "--layers", "3", "--out", out, "--epochs", "1",
                "--holdout", "3", "--device", DEVICE, "--ks", "64"]
    train_selector.main()
    net, layers = selector.load(out)
    assert layers == [3] and net.cfg["n_in"] == runner.n_heads

    # the learned policies in the oracle: all layers, and the layers after 3 with the layer-3-only selector
    ev = os.path.join(tmp, "eval")
    sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", ev, "--device", DEVICE,
                "--window", "1", "--no_stats", "--budgets", "256", "--limit", "3",
                "--selectors", *[f"{t}={p}" for t, p in sels.items()], f"sp3={out}",
                "--policies", *[f"learned_{t}" for t in sels], "learned_gold_sp:g8", "learned_sp3:3"]
    oracle.main()
    with open(os.path.join(ev, "shard0.jsonl")) as f:
        lines = [json.loads(line) for line in f]
    pols = {x["policy"] for x in lines}
    assert pols == {"full", "learned_gold_sp:g8", "learned_sp3:3"} | {f"learned_{t}" for t in sels}, pols
    for x in lines:
        if x["policy"] == "learned_sp3:3":  # layer 3 full, layer 7 at 256 tokens
            assert abs(x["attended"] - (1 + 256 / x["ctx_tokens"]) / 2) < 1e-6, x["attended"]
        elif x["policy"] != "full":
            assert abs(x["attended"] - 256 / x["ctx_tokens"]) < 1e-6, x["attended"]
    try:  # a selector that reads layer 7 cannot select for the layers after 3
        sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", ev + "x",
                    "--device", DEVICE, "--window", "1", "--no_stats", "--selectors", f"a={sels['attn']}",
                    "--policies", "learned_a:3"]
        oracle.main()
        raise AssertionError("learned_a:3 with a layer-7 selector should be refused")
    except SystemExit as e:
        assert "not all <=" in str(e), e
    print("selector ok")


if __name__ == "__main__":
    main()
