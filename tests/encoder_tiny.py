"""The gold IG pipeline for text-reading selectors on tiny random models: the multi-source data builder (fake QA
sources), a record run saving summed gold IG, train_encoder on a tiny ModernBERT, and score_<name> policies with the
trained encoder and a fake XProvence, with compressed reruns.

    python tests/encoder_tiny.py
"""
import contextlib
import glob
import io
import json
import os
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel, XLMRobertaConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_test import DEVICE, tiny_runner  # noqa: E402

from qkvsel import data, igdata, model as qmodel, oracle, scorers, train_encoder  # noqa: E402


def fake_items(task, n=40):
    items = []
    for i in range(n):
        paras = [(f"{task} title {i}-{j}", f"Sentence one of {task} {i}-{j}. The fact {i}-{j} is here. " * 4)
                 for j in range(3)]
        text = paras[1][1]
        b = text.index(f"The fact {i}-{j}" if False else "The fact")
        items.append({"question": f"What about {task} {i}?", "answers": [f"ans{i}"], "paras": paras,
                      "sp": [(1, b, b + len(f"The fact {i}-1 is here."))]})
    return items


def main():
    tmp = tempfile.mkdtemp()
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)

    # 1. pure helpers
    off = np.array([[0, 3], [3, 7], [7, 7], [8, 12]])
    assert np.allclose(scorers.transfer_mass([1, 2, 5, 3], off, np.array([[0, 5], [5, 12]]), 12), [3, 3])
    s = scorers.to_target_tokens(np.array([0.1, 0.9]), np.array([[0, 5], [5, 12]]), off, 12)
    assert np.allclose(s[[0, 1, 3]], [0.1, 0.9, 0.9]) and s[2] == -np.inf

    # 2. data builder: fake QA sources, synthetic tasks on a small paragraph list
    real = igdata.load
    igdata.load = lambda name: fake_items(name)
    paras = [f"Paragraph {i} of filler text about nothing in particular. " * 6 for i in range(400)]
    out = os.path.join(tmp, "igtrain")
    igdata.build(tok, out, {"qa_hotpot": 4, "qa_musique": 2, "vartrack": 2, "niah_multikey": 2}, [1024, 2048],
                 [0.5, 0.5], workers=1, wikitext=paras)
    igdata.load = real
    samples = data.load_samples(glob.glob(os.path.join(out, "igtrain_*.jsonl")))
    with open(os.path.join(out, "spans.json")) as f:
        spans = json.load(f)
    assert len(samples) == 10 and set(spans) == {s["id"] for s in samples}
    for s in samples:
        assert s["ctx_tokens"] <= s["target_length"] and s["evidence"], s["id"]
        for b, e in s["evidence"]:
            ev = s["context"][b:e]
            if s["task"].startswith("qa_"):
                assert ev.startswith("The fact") and ev.endswith("is here."), ev
            elif s["task"] == "vartrack":
                assert ev.startswith("VAR "), ev
            else:
                assert ev.startswith("One of the special magic numbers") and any(a in ev for a in s["answers"]), ev
    assert data.score({"task": "qa_musique", "answers": ["The Ans"]}, "it is the ans!") == 1.0

    # 3. record run: summed gold IG per token
    runner = tiny_runner()
    qmodel.load = lambda *a, **k: runner
    rec = os.path.join(tmp, "rec")
    sys.argv = ["oracle", "--data", os.path.join(out, "igtrain_*.jsonl"), "--out", rec, "--device", DEVICE,
                "--window", "1", "--no_stats", "--save_contrib", "--contrib_sum", "--spans",
                os.path.join(out, "spans.json"), "--record_only", "--ig_steps", "2", "--policies", "contrib_ig"]
    oracle.main()
    z = np.load(os.path.join(rec, "contrib", f"{samples[0]['id']}.npz"))
    assert z["contrib_ig"].ndim == 1 and z["contrib_ig"].dtype == np.float16
    assert len(z["contrib_ig"]) == int(z["ctx_len"])

    # 4. a tiny ModernBERT backbone (the 4B's tokenizer: no cls/sep, falls back to eos)
    bb = os.path.join(tmp, "tinybert")
    cfg = ModernBertConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=2, max_position_embeddings=1024, global_attn_every_n_layers=1,
                           local_attention=64, pad_token_id=tok.pad_token_id, bos_token_id=tok.eos_token_id,
                           eos_token_id=tok.eos_token_id, cls_token_id=tok.eos_token_id, sep_token_id=tok.eos_token_id)
    torch.manual_seed(0)
    ModernBertModel(cfg).save_pretrained(bb)
    tok.save_pretrained(bb)
    enc_out = os.path.join(tmp, "enc")
    sys.argv = ["train_encoder", "--data", os.path.join(out, "igtrain_*.jsonl"), "--run", rec, "--backbone", bb,
                "--out", enc_out, "--spans", os.path.join(out, "spans.json"), "--window", "256", "--epochs", "2",
                "--eval_every", "5", "--holdout", "3", "--workers", "0", "--sp_weight", "0.5", "--device", DEVICE]
    train_encoder.main()
    meta = json.load(open(os.path.join(enc_out, "selector.json")))
    assert meta["window"] == 256 and "target@0.1" in meta["recall"], meta
    assert meta["unit"] == "sent", meta
    x, g = torch.randn(7), torch.tensor([0, 0, 1, 2, 2, 2, 3])
    want = torch.stack([x[g == i].logsumexp(0) for i in range(4)])
    assert torch.allclose(train_encoder.group_logsumexp(x, g, 4), want, atol=1e-6)

    # 4b. the sentence head: local layers see only their window's sentences, global layers all of them
    torch.manual_seed(0)
    h, sid = torch.randn(12, 16), torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    win = torch.arange(12) // 6  # sentences 0-2 in window 0, 3-5 in window 1
    h2 = h.clone()
    h2[6:] += torch.randn(6, 16)  # (a constant shift would vanish in the layer norms)
    for n_local, n_glob, same in ((1, 0, True), (1, 1, False)):
        head = scorers.SentenceHead(16, n_local, n_glob, heads=2).eval()
        a, b = head(h, sid, win), head(h2, sid, win)
        assert a.shape == (6,) and torch.allclose(a[:3], b[:3], atol=1e-5) == same, (n_local, n_glob, a - b)
    enc_sx = os.path.join(tmp, "enc_sx")
    sys.argv = ["train_encoder", "--data", os.path.join(out, "igtrain_*.jsonl"), "--run", rec, "--backbone", bb,
                "--out", enc_sx, "--spans", os.path.join(out, "spans.json"), "--window", "256", "--epochs", "1",
                "--eval_every", "5", "--holdout", "3", "--workers", "0", "--head", "sentx", "--global_layers", "1",
                "--device", DEVICE]
    train_encoder.main()
    meta = json.load(open(os.path.join(enc_sx, "selector.json")))
    assert meta["head"] == {"type": "sentx", "local": 1, "global": 1} and "target@0.1" in meta["recall"], meta

    # 4b2. evidence target: the sentence target is the evidence alone; adaptive-budget metrics on the held-out samples
    enc_ev = os.path.join(tmp, "enc_ev")
    sys.argv = ["train_encoder", "--data", os.path.join(out, "igtrain_*.jsonl"), "--run", rec, "--backbone", bb,
                "--out", enc_ev, "--spans", os.path.join(out, "spans.json"), "--window", "256", "--epochs", "1",
                "--eval_every", "5", "--holdout", "3", "--workers", "0", "--ev_mix", "1", "--device", DEVICE]
    train_encoder.main()
    meta = json.load(open(os.path.join(enc_ev, "selector.json")))
    assert meta["ev_mix"] == 1 and 0 < meta["recall"]["keep@cp0.9"] <= 1 and "sp@cp0.9" in meta["recall"], meta
    n_ig = meta["n_train"]

    # 4b3. evidence-only samples (qkvsel.stdata: no gold IG record) join the training with --ev_mix 1, two spans files
    from qkvsel import stdata
    st = os.path.join(tmp, "sttrain")
    stdata.build(tok, st, {"st_track": 6}, [1024, 2048], [0.5, 0.5], workers=1, wikitext=paras)
    enc_st = os.path.join(tmp, "enc_st")
    sys.argv = ["train_encoder", "--data", os.path.join(out, "igtrain_*.jsonl"), os.path.join(st, "sttrain_*.jsonl"),
                "--run", rec, "--backbone", bb, "--out", enc_st, "--spans", os.path.join(out, "spans.json"),
                os.path.join(st, "spans.json"), "--window", "256", "--epochs", "1", "--eval_every", "5", "--holdout",
                "3", "--workers", "0", "--ev_mix", "1", "--device", DEVICE]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        train_encoder.main()
    meta = json.load(open(os.path.join(enc_st, "selector.json")))
    assert meta["n_train"] > n_ig, (meta["n_train"], n_ig)
    assert "  st_track: sp@0.03" in buf.getvalue() or "  qa_hotpot: sp@0.03" in buf.getvalue(), buf.getvalue()
    sys.argv = ["train_encoder", "--data", os.path.join(st, "sttrain_*.jsonl"), "--run", rec, "--backbone", bb,
                "--out", enc_st + "x", "--window", "256", "--epochs", "1", "--workers", "0", "--device", DEVICE]
    try:  # without --ev_mix 1 there is no target for them
        train_encoder.main()
        raise AssertionError("trained on samples without gold IG")
    except SystemExit as e:
        assert "0 training" in str(e), e
    d = train_encoder.Data([], rec, tok, tok, 256, "gold_ig", {}, ev_mix=0.5)
    t, sent, sp = d.targets(np.array([1.0, 1, 0, 0, 0, 0]), np.array([1.0, 1, 0, 0, 0, 0]),
                            np.array([[0, 2], [2, 7], [7, 10], [10, 15], [15, 18], [18, 23]]), "ab xyz. cd uvw. ef ghi.",
                            np.array([[0, 2], [2, 7], [7, 10], [10, 15], [15, 18], [18, 23]]), [(15, 23)])
    assert np.allclose(t, [0.5, 0, 0.5]), t  # half gold IG (sentence 0), half evidence (sentence 2)

    # 4c. relay head: new blocks are the identity; trained ones carry information between context tokens only
    # through the relay tokens (every token moves when one far token changes)
    torch.manual_seed(0)
    rh = scorers.RelayHead(16, layers=2, slots=4, heads=2).eval()
    h, qh = torch.randn(10, 16), torch.randn(3, 16)
    assert torch.allclose(rh(h, qh), rh.out(rh.norm(h))[:, 0], atol=1e-6)
    for blk in list(rh.gather) + list(rh.bcast):
        torch.nn.init.normal_(blk.o.weight, std=0.3)
        torch.nn.init.normal_(blk.ff[2].weight, std=0.3)
    h2 = h.clone()
    h2[9] += torch.randn(16)
    a, b = rh(h, qh), rh(h2, qh)
    assert a.shape == (10,) and not torch.allclose(a[:9], b[:9], atol=1e-4)
    enc_rl = os.path.join(tmp, "enc_rl")
    sys.argv = ["train_encoder", "--data", os.path.join(out, "igtrain_*.jsonl"), "--run", rec, "--backbone", bb,
                "--out", enc_rl, "--spans", os.path.join(out, "spans.json"), "--window", "256", "--epochs", "1",
                "--eval_every", "5", "--holdout", "3", "--workers", "0", "--head", "relay", "--slots", "4",
                "--device", DEVICE]
    train_encoder.main()
    meta = json.load(open(os.path.join(enc_rl, "selector.json")))
    assert meta["head"] == {"type": "relay", "layers": 2, "slots": 4} and "target@0.1" in meta["recall"], meta

    # 4d. shortlist helpers, then a stage-2 encoder re-reading the stage-1 (enc_out) shortlist
    ctx = "Alpha one. Beta two is long here. Gamma three. Delta four."
    e = tok(ctx, add_special_tokens=False, return_offsets_mapping=True)
    off_c = np.asarray(e.offset_mapping).reshape(-1, 2)
    sid_c = scorers.sentence_ids_of(ctx, off_c)
    lg = np.where(np.isin(sid_c, [0, 2]), 5.0, -5.0)  # sentences 0 and 2 best
    pcs = scorers.shortlist(ctx, off_c, lg, int((sid_c == 0).sum() + (sid_c == 2).sum()))
    assert [ctx[b:e2] for b, e2 in pcs] == ["Alpha one.", " Gamma three."], pcs
    _, wh, o = scorers.short_windows(tok, "q?", ctx, pcs, 1000)
    assert scorers.inside(o, pcs).all() and "".join(ctx[b:e2] for b, e2 in o) == "Alpha one. Gamma three."
    assert scorers.shortlist(ctx, off_c, lg, 10**6) == [(0, len(ctx))]
    enc_s2 = os.path.join(tmp, "enc_s2")
    buf_s2 = __import__("io").StringIO()
    sys.argv = ["train_encoder", "--data", os.path.join(out, "igtrain_*.jsonl"), "--run", rec, "--backbone", bb,
                "--out", enc_s2, "--spans", os.path.join(out, "spans.json"), "--window", "256", "--epochs", "1",
                "--eval_every", "5", "--holdout", "3", "--workers", "0", "--stage1", enc_out, "--short_tokens", "128",
                "--device", DEVICE]
    with __import__("contextlib").redirect_stdout(buf_s2):
        train_encoder.main()
    assert "stage-1 shortlist (128 tokens) holds" in buf_s2.getvalue(), buf_s2.getvalue()
    assert os.path.exists(os.path.join(enc_out, "shortlists_128.json"))
    meta = json.load(open(os.path.join(enc_s2, "selector.json")))
    assert meta["stage1"] == enc_out and meta["short_tokens"] == 128, meta
    rr = scorers.load(f"enc:{enc_s2}")
    assert isinstance(rr, scorers.RerankScorer)
    small = scorers.load(f"enc:{enc_s2}::64")  # a smaller stage-1 window, stage 2 as trained
    assert small.stage1.window == 64 and small.stage2.window == rr.stage2.window and rr.stage1.window != 64
    ctx_ids, tgt_off = scorers.target_offsets(tok, samples[0]["context"], qmodel.USER)
    m = rr.score_tokens(samples[0], tgt_off)
    s1, off1 = rr.stage1.encoder_scores(scorers.question_text(samples[0]), samples[0]["context"])
    ins = scorers.inside(tgt_off, scorers.shortlist(samples[0]["context"], off1, s1, 128))
    assert m.shape == (len(ctx_ids),) and ins.any() and (~ins).any()
    assert m[~ins].max() < 1e-15 and m[ins].max() > 1e-6  # kept sentences rank first
    # 4e. fine-tune that stage 2 (--init) with the set terms: calibrated, absolute scores, the th<p> metrics
    enc_bc = os.path.join(tmp, "enc_bc")
    buf_bc = io.StringIO()
    sys.argv = ["train_encoder", "--data", os.path.join(out, "igtrain_*.jsonl"), "--run", rec, "--backbone", bb,
                "--out", enc_bc, "--spans", os.path.join(out, "spans.json"), "--window", "256", "--epochs", "1",
                "--eval_every", "5", "--holdout", "3", "--workers", "0", "--stage1", enc_out, "--short_tokens", "128",
                "--init", enc_s2, "--ev_mix", "1", "--ev_balance", "piece", "--bce_weight", "1", "--cover_weight", "1",
                "--keep", "last", "--device", DEVICE]
    with contextlib.redirect_stdout(buf_bc):
        train_encoder.main()
    log = buf_bc.getvalue()
    assert f"initialized from {enc_s2}" in log and "all@p0.5" in log and "all@cp0.9" in log, log
    meta = json.load(open(os.path.join(enc_bc, "selector.json")))
    assert meta["bce_weight"] == 1 and meta["cover_weight"] == 1 and meta["init"] == enc_s2, meta
    assert meta["step"] > 0 and "listwise" in meta["recall"] and "(the last checkpoint" in log, meta
    bc = scorers.load(f"enc:{enc_bc}")
    assert bc.stage2.absolute and not bc.stage1.absolute and not rr.stage2.absolute
    s2, off2 = bc.stage2.encoder_scores(scorers.question_text(samples[0]), samples[0]["context"])
    mb = bc.score_tokens(samples[0], tgt_off)
    assert np.isfinite(mb).all() and mb.max() > 0

    # 5. a fake XProvence (random XLM-R + token head, the 4B's tokenizer), saved like the real repo
    xp = os.path.join(tmp, "xprov")
    xcfg = XLMRobertaConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                            intermediate_size=64, max_position_embeddings=520, pad_token_id=1)
    xcfg.save_pretrained(xp)
    tok.save_pretrained(xp)
    from safetensors.torch import save_file
    net = scorers.XProvenceHead(xcfg)
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, os.path.join(xp, "model.safetensors"))
    sc = scorers.load(f"xprovence:128:{xp}")
    ctx_ids, tgt_off = scorers.target_offsets(tok, samples[0]["context"], qmodel.USER)
    t = sc.score_tokens(samples[0], tgt_off)
    assert t.shape == (len(ctx_ids),) and np.isfinite(t).all() and 0 <= t.min() and t.max() <= 1

    # 6. score_ policies in the oracle, masked and compressed
    ev = os.path.join(tmp, "ev")
    sys.argv = ["oracle", "--data", os.path.join(out, "igtrain_qa_*.jsonl"), "--out", ev, "--device", DEVICE,
                "--window", "1", "--no_stats", "--no_gold", "--budgets", "128", "--compress", "renum", "--scorers",
                f"enc=enc:{enc_out}", f"xp=xprovence:128:{xp}", f"sx=enc:{enc_sx}", f"rl=enc:{enc_rl}",
                f"s2=enc:{enc_s2}", f"bc=enc:{enc_bc}", "--policies", "score_enc:s4", "score_xp:g16:s4",
                "score_sx:sent:s4", "score_rl:sent:s4", "score_s2:sent:s4", "score_enc:sent:s4:cp0.5",
                "score_bc:sent:s4:th0.5"]
    oracle.main()
    lines = [json.loads(x) for p in glob.glob(os.path.join(ev, "shard*.jsonl")) for x in open(p)]
    by = {(x["id"], x["policy"], x["budget"]): x for x in lines}
    for i in sorted({x["id"] for x in lines}):
        assert "score_enc_s" in by[i, "full", None] and "score_xp_s" in by[i, "full", None]
        assert "score_sx_s" in by[i, "full", None] and (i, "score_sx:sent:s4@renum", 128) in by
        assert (i, "score_rl:sent:s4@renum", 128) in by and (i, "score_s2:sent:s4@renum", 128) in by
        thl = by[i, "score_bc:sent:s4:th0.5", 128]
        assert 0 < thl["attended"] <= 128 / by[i, "full", None]["ctx_tokens"] + 1e-6, thl
        cpl = by[i, "score_enc:sent:s4:cp0.5", 128]
        assert 0 < cpl["attended"] <= 128 / by[i, "full", None]["ctx_tokens"] + 1e-6, cpl
        for p in ("score_enc:s4", "score_xp:g16:s4"):
            for m in ("", "@renum"):
                assert (i, p + m, 128) in by, (i, p + m)
            assert abs(by[i, p, 128]["attended"] - 128 / by[i, "full", None]["ctx_tokens"]) < 1e-6
    # 7. leakage check: the training data against itself overlaps completely
    from qkvsel import leakcheck
    sys.argv = ["leakcheck", "--train", os.path.join(out, "igtrain_qa_*.jsonl"), "--eval",
                os.path.join(out, "igtrain_qa_*.jsonl"), "--eval_spans", os.path.join(out, "spans.json"),
                "--out", os.path.join(tmp, "seen.json")]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        leakcheck.main()
    rep = buf.getvalue()
    assert "in training evidence 100.0%" in rep and "questions 0 " not in rep, rep
    seen = json.load(open(os.path.join(tmp, "seen.json")))
    assert seen and all(v == 1.0 for v in seen.values() if v is not None), seen

    # 8. selcheck: what the selector keeps of the evidence, and the run split by it and by leakage
    from qkvsel import selcheck
    sys.argv = ["selcheck", "--data", os.path.join(out, "igtrain_qa_*.jsonl"), "--spans",
                os.path.join(out, "spans.json"), "--scorers", f"sx=enc:{enc_sx}", "--budgets", "128", "100000",
                "--cp", "0.5", "1", "--show", "1",
                "--run", ev, "--leak", os.path.join(tmp, "seen.json"), "--device", DEVICE]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        selcheck.main()
    rep = buf.getvalue()
    assert "budget 100000: sp 1.000  all 1.000  para 1.000" in rep, rep  # everything kept
    assert "cp0.5    : sp" in rep and "cp1      : sp 1.000  all 1.000" in rep, rep
    assert "score_sx:sent:s4@renum" in rep and ("all kept n=" in rep or "missed n=" in rep), rep
    assert "unseen n=" in rep and "seen n=" in rep, rep
    assert "-- " in rep and "kept" in rep and ("  * " in rep or "  - " in rep), rep  # --show
    print("encoder_tiny OK")


if __name__ == "__main__":
    main()
