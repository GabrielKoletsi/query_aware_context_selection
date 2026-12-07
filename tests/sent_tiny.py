""":sent / :sentm policies (whole sentences instead of token spans): sentence ids, the selection itself, and an end to
end oracle run with --compress renum on the tiny random model.

    python tests/sent_tiny.py
"""
import glob
import json
import os
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_test import DEVICE, tiny_runner  # noqa: E402

from qkvsel import data, model as qmodel, oracle, scorers, selection  # noqa: E402


def main():
    # 1. sentence ids: newlines and . ! ? end sentences; long sentences are split
    ctx = 'Title A\nFirst one. Second "quoted." Third!\nNo end'
    starts = [0, 6, 8, 14, 19, 21, 26, 36, 43, 46]  # 'Second' split in two tokens
    off = np.array([[b, b + 1] for b in starts])
    sid = selection.sentence_ids(ctx, off)
    assert sid.tolist() == [0, 0, 1, 1, 2, 2, 2, 3, 4, 4], sid
    assert selection.sentence_ids(ctx, off, max_len=2).tolist() == [0, 0, 1, 1, 2, 2, 3, 4, 5, 5]
    # tokens that carry the space before a word (byte-level BPE) and whitespace-only tokens
    spaced = np.array([[0, 5], [5, 7], [7, 8], [8, 13], [13, 18], [18, 25]])  # 'Title',' A','\n','First',' one.',' Second'
    assert selection.sentence_ids(ctx, spaced).tolist() == [0, 0, 0, 1, 1, 2], selection.sentence_ids(ctx, spaced)

    # 2. selection: whole sentences, best summed (or mean) score first, then single tokens fill what is left
    sid = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
    s = torch.tensor([[1., 1., 1., 0., 5., 0., 0.5, 0.5, 0.5, 0.5]])
    k = selection.sent_keep(s, sid, 5)  # sums 3, 5, 0, 2: sentence 1, then 0 fits exactly
    assert k[0].tolist() == [True] * 5 + [False] * 5, k
    k = selection.sent_keep(s, sid, 4, how="mean")  # means 1, 2.5, 0, 0.5: 1, then 0 and 3 do not fit, 2 does, + 1 token
    assert k[0, 3:6].all() and k[0, :3].sum() == 1 and int(k.sum()) == 4, k
    k = selection.sent_keep(s, sid, 4, sink=1)  # token 0 forced, sentence 1, then 2
    assert k[0].tolist() == [True, False, False, True, True, True, False, False, False, False], k

    # 3. end to end: tokenization offsets -> sentence ids -> compressed runs
    tmp = tempfile.mkdtemp()
    data.DATA = tmp
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    data.build_ruler(tok, [2048], 3, 0, haystack="noise", tasks=["vartrack"])
    runner = tiny_runner()
    qmodel.load = lambda *a, **k: runner
    sample = data.load_samples(glob.glob(os.path.join(tmp, "ruler_vartrack_*.jsonl")))[0]
    ids, off = scorers.target_offsets(runner.tok, sample["context"], qmodel.USER)
    sid = selection.sentence_ids(sample["context"], off)
    assert len(sid) == len(ids) and (np.diff(sid) >= 0).all() and sid[-1] > 10, sid[-1]
    for j in np.nonzero(np.diff(sid))[0][:50]:  # a new sentence never starts with the end of the previous one
        first = sample["context"][off[j + 1][0]: off[j + 1][1]].strip()
        assert first == "" or first[0] not in ".!?", (j, first)
    out = os.path.join(tmp, "run")
    sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", out, "--device", DEVICE,
                "--window", "1", "--no_stats", "--no_gold", "--budgets", "256", "--compress", "renum",
                "--policies", "from_layer:3:g16", "from_layer:3:sent", "from_layer:3:g16:sentm:s4"]
    oracle.main()
    lines = [json.loads(x) for p in glob.glob(os.path.join(out, "shard*.jsonl")) for x in open(p)]
    pol = {x["policy"] for x in lines}
    assert {"from_layer:3:sent", "from_layer:3:sent@renum", "from_layer:3:g16:sentm:s4@renum"} <= pol, pol
    assert all(x["sentences"] > 10 for x in lines if x["policy"] == "full")
    # 4. retrieval scorers: BM25 and a (tiny random) embedder, per sentence or chunk, in the oracle
    assert scorers.bm25("capital of France", ["Paris is the capital of France.", "A cat."]).argmax() == 0
    segs = scorers.segments(sample["context"], off)
    assert segs[0][0] == 0 and segs[-1][1] == len(off) and len(segs) == sid[-1] + 1
    assert all(e == b2 for (_, e), (b2, _) in zip(segs, segs[1:]))
    t = scorers.BM25Scorer().score_tokens(sample, off)
    assert t.shape == (len(off),) and all(len(set(t[b:e].tolist())) == 1 for b, e in segs)
    from transformers import BertConfig, BertModel
    tiny = BertModel(BertConfig(vocab_size=len(runner.tok), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                intermediate_size=64, max_position_embeddings=512)).eval()
    emb = scorers.EmbedScorer(tiny, runner.tok, "query: ", "document: ", 512, chunk=64)
    t = emb.score_tokens(sample, off)
    assert t.shape == (len(off),) and np.abs(t).max() <= 1 + 1e-5 and len(set(t[:64].tolist())) == 1
    scorers.load_embedder = lambda name, chunk=0, device="cpu": scorers.EmbedScorer(
        tiny, runner.tok, "query: ", "document: ", 512, chunk)
    out = os.path.join(tmp, "run2")
    sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", out, "--device", DEVICE,
                "--window", "1", "--no_stats", "--no_gold", "--budgets", "256", "--compress", "renum",
                "--scorers", "bm=bm25", "bmc=bm25:32", "em=emb:tiny", "--policies", "score_bm:sentm:s4",
                "score_bmc:g16:s4", "score_em:sentm:s4"]
    oracle.main()
    lines = [json.loads(x) for p in glob.glob(os.path.join(out, "shard*.jsonl")) for x in open(p)]
    pol = {x["policy"] for x in lines}
    assert {"score_bm:sentm:s4@renum", "score_bmc:g16:s4@renum", "score_em:sentm:s4@renum"} <= pol, pol
    assert all("score_bm_s" in x and "score_em_s" in x for x in lines if x["policy"] == "full")
    for bad in ("from_layer:3:sent:sm4", "layerwise:sent"):
        try:
            selection.parse_policy(bad)
            raise AssertionError(f"{bad} accepted")
        except ValueError:
            pass
    print("sent_tiny OK")


if __name__ == "__main__":
    main()
