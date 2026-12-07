"""Batched selection (scorers.score_tokens_batch, serve.select_batch, serve selbench) gives what one-by-one scoring
gives, on an untrained tiny encoder and a rerank of two; transfer_mass's vectorized owner map equals the loop.

    python tests/selbatch_tiny.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lme_tiny import fake_item  # noqa: E402

from qkvsel import data, lmedata, model as qmodel, scorers, selection, serve  # noqa: E402


def old_transfer_mass(values, src_off, dst_off, n_chars):
    owner = np.full(n_chars + 1, -1, dtype=np.int64)
    for i, (b, e) in enumerate(dst_off):
        if e > b:
            owner[b:e] = i
    pos = np.where(owner >= 0, np.arange(n_chars + 1), n_chars + 1)
    nxt = np.append(owner, -1)[np.minimum.accumulate(pos[::-1])[::-1]]
    out = np.zeros(len(dst_off))
    starts = np.clip(src_off[:, 0], 0, n_chars)
    tgt = nxt[starts]
    ok = (tgt >= 0) & (src_off[:, 1] > src_off[:, 0])
    np.add.at(out, tgt[ok], np.asarray(values, dtype=np.float64)[ok])
    return out


def make_encoder(tmp, tok, name, stage1=None):
    bb = os.path.join(tmp, "tinybert")
    if not os.path.exists(bb):
        cfg = ModernBertConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=2, max_position_embeddings=1024, global_attn_every_n_layers=1,
                               local_attention=64, pad_token_id=tok.pad_token_id, bos_token_id=tok.eos_token_id,
                               eos_token_id=tok.eos_token_id, cls_token_id=tok.eos_token_id,
                               sep_token_id=tok.eos_token_id)
        torch.manual_seed(0)
        ModernBertModel(cfg).save_pretrained(bb)
        tok.save_pretrained(bb)
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    torch.manual_seed(len(name))
    net = scorers.EncoderSelector(bb)
    torch.save(net.state_dict(), os.path.join(d, "selector.pt"))
    meta = {"backbone": bb, "window": 200, "unit": "sent"}
    if stage1:
        meta.update(stage1=stage1, short_tokens=300)
    json.dump(meta, open(os.path.join(d, "selector.json"), "w"))
    return d


def main():
    rng = np.random.default_rng(0)  # 1. transfer_mass
    for _ in range(20):
        n = 200
        cuts = np.sort(rng.choice(np.arange(1, n), 30, replace=False))
        dst = np.stack([np.r_[0, cuts], np.r_[cuts, n]], 1)
        e = rng.random(len(dst)) < 0.2
        dst[e, 1] = dst[e, 0]  # some empty tokens
        dst[3] = [dst[2][0], dst[4][1]]  # an overlapping token
        src = np.sort(rng.integers(0, n, (40, 2)), 1)
        v = rng.random(40)
        assert np.allclose(scorers.transfer_mass(v, src, dst, n), old_transfer_mass(v, src, dst, n))

    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)  # 2. batched = one by one
    tmp = tempfile.mkdtemp()
    items = [fake_item(k, "single-session-user", f"Target{k}") for k in range(5)]
    lmedata.build(tok, tmp, [1024], items)
    samples = data.load_samples([os.path.join(tmp, "lme_ssu_1024.jsonl")])
    s1 = make_encoder(tmp, tok, "s1")
    rr = make_encoder(tmp, tok, "rr", stage1=s1)
    for path in (s1, rr):
        sc = scorers.load(f"enc:{path}")
        assert isinstance(sc, scorers.RerankScorer) == (path == rr)
        for stage in ([sc.stage1, sc.stage2] if path == rr else [sc]):
            stage.batch = 3  # windows of different requests share a forward pass
        offs = [scorers.target_offsets(tok, s["context"], qmodel.USER)[1] for s in samples]
        one = [sc.score_tokens(s, o) for s, o in zip(samples, offs)]
        many = scorers.score_tokens_batch(sc, samples, offs)
        for a, b in zip(one, many):
            assert a.shape == b.shape and np.allclose(a, b, rtol=1e-4, atol=1e-30), (path, np.abs(a - b).max())
        sel, split = serve.select_batch(sc, tok, samples, 0.9, 256, 4)
        for s, (keep, off), x, o in zip(samples, sel, one, offs):
            assert (off == o).all()
            ref = selection.sent_keep(torch.from_numpy(x)[None], torch.from_numpy(selection.sentence_ids(
                s["context"], o)), 256, sink=4, cp=0.9)[0].numpy()
            assert (keep == ref).all()
        assert set(split) == {"tokenize_sentences", "score", "cutoff"}
    out = os.path.join(tmp, "selbench.json")  # 3. the benchmark and the batched prompts step
    serve.main(["selbench", "--data", os.path.join(tmp, "lme_*.jsonl"), "--scorer", f"rr=enc:{rr}", "--n", "5",
                "--batches", "1", "2", "4", "--win_batch", "3", "--device", "cpu", "--out", out])
    res = json.load(open(out))
    assert set(res["batches"]) == {"1", "2", "4"} and all(r["differ_from_first"] == 0 for r in res["batches"].values())
    assert res["amp"] == "bfloat16" and res["gpu"] == "cpu"
    keeps = os.path.join(tmp, "keeps.npz")  # save one run's selections, compare another (fp16 forced) against them
    serve.main(["selbench", "--data", os.path.join(tmp, "lme_*.jsonl"), "--scorer", f"rr=enc:{rr}", "--n", "5",
                "--batches", "1", "--device", "cpu", "--out", out, "--save_keeps", keeps])
    os.environ["QKV_AMP"] = "fp16"
    serve.main(["selbench", "--data", os.path.join(tmp, "lme_*.jsonl"), "--scorer", f"rr=enc:{rr}", "--n", "5",
                "--batches", "1", "--device", "cpu", "--out", out, "--compare", keeps])
    del os.environ["QKV_AMP"]
    res = json.load(open(out))  # on CPU autocast is off, so the selections are the same
    assert res["amp"] == "float16" and res["compare"]["requests"] == 5 and res["compare"]["differ"] == 0, res
    assert res["compare"]["kept_overlap_min"] == 1.0
    pr = os.path.join(tmp, "p.jsonl")
    serve.main(["prompts", "--data", os.path.join(tmp, "lme_*.jsonl"), "--spans", os.path.join(tmp, "spans.json"),
                "--scorer", f"rr=enc:{rr}", "--batch", "2", "--device", "cpu", "--out", pr])
    rows = [json.loads(x) for x in open(pr)]
    assert len(rows) == 5 and all(r["select_batch"] == 2 for r in rows)
    print("selbatch_tiny OK")


if __name__ == "__main__":
    sys.exit(main())
