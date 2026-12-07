"""The no-cap cutoff (budget 0) and qkvsel.cost on the tiny random model, with BM25 as the selector.

    python tests/cost_tiny.py
"""
import glob
import json
import os
import sys
import tempfile

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_test import DEVICE, tiny_runner  # noqa: E402
from lme_tiny import fake_item  # noqa: E402

from qkvsel import cost, data, lmedata, model as qmodel, oracle, selcheck, selection  # noqa: E402


def main():
    # 1. sent_keep: budget 0 = no cap with cp, an error without
    sid = torch.arange(40).repeat_interleave(10)  # 40 sentences of 10 tokens
    s = torch.zeros(1, 400)
    s[0, ::10] = torch.linspace(1, 2, 40)  # positive mass in every sentence: cp0.999 needs nearly all of them
    capped = selection.sent_keep(s, sid, 100, cp=0.999)[0]
    free = selection.sent_keep(s, sid, 0, cp=0.999)[0]
    assert capped.sum() == 100 and free.sum() > 300, (int(capped.sum()), int(free.sum()))
    for bad in (lambda: selection.sent_keep(s, sid, 0),):
        try:
            bad()
            raise AssertionError("budget 0 without cp accepted")
        except ValueError:
            pass

    # 2. data: fake LongMemEval items at 1024 tokens
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    tmp = tempfile.mkdtemp()
    lmedata.build(tok, tmp, [1024], [fake_item(k, "single-session-user", f"Target{k}") for k in range(3)])
    files = os.path.join(tmp, "lme_*.jsonl")
    spans = os.path.join(tmp, "spans.json")

    # 3. oracle: budget 0 runs only the cp policies
    runner = tiny_runner()
    qmodel.load = lambda *a, **k: runner
    out = os.path.join(tmp, "run")
    sys.argv = ["oracle", "--data", files, "--out", out, "--budgets", "256", "0", "--device", DEVICE, "--window", "1",
                "--no_stats", "--no_gold", "--compress", "renum", "--scorers", "bm=bm25", "--spans", spans,
                "--policies", "score_bm:sent:s4", "score_bm:sent:s4:cp0.9"]
    oracle.main()
    lines = [json.loads(x) for p in glob.glob(os.path.join(out, "shard*.jsonl")) for x in open(p)]
    got = {(x["policy"], x["budget"]) for x in lines if x["policy"] != "full"}
    assert got == {("score_bm:sent:s4", 256), ("score_bm:sent:s4:cp0.9", 256), ("score_bm:sent:s4:cp0.9", 0),
                   ("score_bm:sent:s4@renum", 256), ("score_bm:sent:s4:cp0.9@renum", 256),
                   ("score_bm:sent:s4:cp0.9@renum", 0)}, got

    # 4. selcheck with --cp_cap 0
    sys.argv = ["selcheck", "--data", files, "--spans", spans, "--scorers", "bm=bm25", "--budgets", "256",
                "--cp", "0.9", "--cp_cap", "0", "--device", DEVICE]
    selcheck.main()

    # 5. cost: the tiny model as the reader (plain attention), capped and uncapped
    runner.text.config._attn_implementation = "sdpa"
    cost.load_reader = lambda name, gpus, dtype: (runner.model, tok, [DEVICE])
    res = os.path.join(tmp, "cost.jsonl")
    for cap in ("32", "0"):
        sys.argv = ["cost", "--data", files, "--scorer", "bm=bm25", "--cp", "0.9", "--budget", cap,
                    "--selector_device", DEVICE, "--new_tokens", "4", "--out", res]
        cost.main()
    rows = [json.loads(x) for x in open(res)]
    assert len(rows) == 6, len(rows)
    for r in rows:
        assert r["kept_tokens"] <= (32 if r["budget"] == 32 else r["ctx_tokens"]), r
        assert r["sel_prompt_tokens"] < r["full_prompt_tokens"], r
        assert all(r[k] > 0 for k in ("select_s", "sel_prefill_s", "sel_gen_s", "full_prefill_s", "full_gen_s")), r
    assert max(r["kept_tokens"] for r in rows if r["budget"] == 0) > 32
    sys.argv = ["cost", "--summary", res]
    cost.main()
    print("cost_tiny OK")


if __name__ == "__main__":
    sys.exit(main())
