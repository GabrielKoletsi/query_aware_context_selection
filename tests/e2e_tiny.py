"""End-to-end run (GPU if available) of data -> oracle -> analyze with the tiny random model from smoke_test.py.

Builds noise-haystack RULER samples at 2k tokens plus one fake multiple-choice sample in a temp dir, runs the
oracle on them and the analysis on the result. Checks plumbing only (a random model scores ~0).

    python tests/e2e_tiny.py
"""
import glob
import json
import os
import sys
import tempfile

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_test import DEVICE, tiny_runner  # noqa: E402

from qkvsel import analyze, babi, data, hotpot_spans, model as qmodel, oracle, paired  # noqa: E402
import random  # noqa: E402


def main():
    tmp = tempfile.mkdtemp()
    data.DATA = tmp
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    data.build_ruler(tok, [2048], 2, 0, haystack="noise")
    ctx = "Please read the following text.\n\n<text>\n" + " ".join(["The sky is blue."] * 300) + "\n</text>"
    with open(os.path.join(tmp, "longbench_v2.jsonl"), "w") as f:
        f.write(json.dumps({"id": "lbv2-x", "bench": "longbench_v2", "task": "fake", "target_length": 2048,
                            "ctx_tokens": data.ctx_tokens(tok, ctx), "context": ctx, "query": "\n\nWhich? (A) a (B) b (C) c (D) d",
                            "answer_prefix": "The correct answer is (", "answers": ["B"], "mcq": True}) + "\n")
    for p in sorted(os.listdir(tmp)):
        with open(os.path.join(tmp, p)) as f:
            s = json.loads(f.readline())
        print(f"{p}: ctx_tokens={s['ctx_tokens']} answers={s['answers']}")
        assert s["ctx_tokens"] <= 2048

    runner = tiny_runner()
    qmodel.load = lambda *a, **k: runner
    out = os.path.join(tmp, "run")
    sys.argv = ["oracle", "--data", os.path.join(tmp, "*.jsonl"), "--out", out, "--budgets", "256", "512",
                "--device", DEVICE, "--policies", "oracle_layer", "oracle_sum", "from_layer:3", "random", "recent",
                "from_layer:3:t0.5:s2:r2:w64"]
    oracle.main()
    oracle.main()  # resume: everything is done, nothing is rerun
    with open(os.path.join(out, "shard0.jsonl")) as f:
        lines = [json.loads(line) for line in f]
    n_samples = len({x["id"] for x in lines})
    assert n_samples == 9 and len(lines) == n_samples * 13, (n_samples, len(lines))
    sys.argv = ["analyze", out, "--budgets", "256", "512", "--budget", "256", "--n_kv", str(runner.n_kv),
                "--window", "64"]
    analyze.main()
    print(sorted(os.listdir(os.path.join(out, "analysis"))))

    out2 = os.path.join(tmp, "rec")
    sys.argv = ["oracle", "--data", os.path.join(tmp, "*.jsonl"), "--out", out2, "--device", DEVICE, "--record_only"]
    oracle.main()
    with open(os.path.join(out2, "shard0.jsonl")) as f:
        lines = [json.loads(line) for line in f]
    assert len(lines) == n_samples and all(x["policy"] == "full" for x in lines)
    import numpy as np
    z = np.load(sorted(glob.glob(os.path.join(out2, "stats", "*.npz")))[0])
    assert {"mass", "mass_t0.25", "mass_t0.5", "mass_t2", "max"} <= set(z.files), z.files
    print("record_only ok:", z.files)

    # token-level selection (--window 1): plain top-k tokens, sliding spans, 32-token windows built from token stats
    out3 = os.path.join(tmp, "tok")
    pols = ["from_layer:3", "from_layer:3:cum", "from_layer:3:sm16", "from_layer:3:cum:sm16", "from_layer:3:w32",
            "from_layer:3:g8", "from_layer:3:seg16", "oracle_sum", "from_layer:3:g8:o4", "from_layer:3:g8:o-4",
            "from_layer:3:mx16", "from_layer:3:g8:p0.5", "oracle_sum:g8", "contrib", "contrib:g8", "contrib:abs:g8", "contrib_ig", "contrib_ig:abs:g8",
            "contrib_decoy", "contrib_ig_decoy", "contrib_ig_self", "contrib_ig_self:abs"]
    sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", out3, "--device", DEVICE,
                "--window", "1", "--no_stats", "--save_mass", "--save_contrib", "--budgets", "256", "--policies", *pols]
    oracle.main()
    with open(os.path.join(out3, "shard0.jsonl")) as f:
        lines = [json.loads(line) for line in f]
    n_self = sum(1 for x in lines if x["policy"] == "full" and "self_hit" not in x)  # empty full answer: no self target
    assert len(lines) == 2 * (1 + len(pols)) - 2 * n_self and not os.listdir(os.path.join(out3, "stats")), len(lines)
    zm = np.load(sorted(glob.glob(os.path.join(out3, "mass", "*.npz")))[0])
    assert zm["mass"].shape == (2, int(zm["ctx_len"])), zm["mass"].shape
    zc = np.load(sorted(glob.glob(os.path.join(out3, "contrib", "*.npz")))[0])
    assert zc["grad"].shape == (2, int(zc["ctx_len"])) and np.isfinite(zc["grad"]).all(), zc["grad"].shape
    assert {"contrib_ig", "contrib_decoy", "contrib_ig_decoy"} <= set(zc.files), zc.files
    assert n_self == 2 or "contrib_ig_self" in zc.files
    full = {x["id"]: x for x in lines if x["policy"] == "full"}
    assert all(x["self_hit"] == 1 for x in full.values() if "self_hit" in x)  # full reproduces itself
    for x in full.values():  # same target when full is right: the self gradient is the gold one, so the same keep set
        if x.get("full_right"):
            assert all(y["pred"] == z["pred"] for y in lines for z in lines if y["id"] == z["id"] == x["id"]
                       and y["policy"] == "contrib_ig_self" and z["policy"] == "contrib_ig")
    assert all("decoy_hit" in x and "decoy_in_ctx" in x for x in lines), lines[0].keys()
    assert {x["policy"] for x in lines} >= {"contrib_ig", "contrib_decoy"}
    sys.argv = ["paired", out3, "--ref", "from_layer:3:g8", "--n_boot", "200"]
    paired.main()
    sys.argv = ["paired", out3, "--ref", "full", "--n_boot", "200"]
    paired.main()
    sys.argv = ["paired", out3, "--ref", "full", "--metric", "decoy_hit", "--n_boot", "200"]
    paired.main()
    assert all(0 <= x["f1"] <= 1 for x in lines)
    for x in lines:  # runs without the field: recomputed from the data files, the same value
        del x["f1"]
    out4 = os.path.join(tmp, "nof1")
    os.makedirs(out4)
    with open(os.path.join(out4, "shard0.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in lines)
    for x in lines:  # paired scores F1 on QA tasks only
        x["task"] = "qa_hotpot"
    with open(os.path.join(out4, "shard0.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in lines)
    sys.argv = ["paired", out4, "--ref", "full", "--metric", "f1", "--n_boot", "200", "--data", os.path.join(tmp, "*.jsonl")]
    paired.main()
    if n_self < 2:
        sys.argv = ["paired", out3, "--ref", "full", "--metric", "self_hit", "--n_boot", "200"]
        paired.main()
    # HotpotQA evidence spans: a synthetic item through make_qa, the spans must cut out exactly its sentences
    sents = {"Alpha": ["Alpha was founded in 1901. ", "It lies on the river Zed."],
             "Beta": ["Beta is a town. ", "Its mayor is Carol Smith. ", "Beta has a mill."],
             "Gamma": ["Gamma is unrelated."]}
    ex = {"question": "Who is mayor of the town on the Zed?", "answer": "Carol Smith",
          "context": {"title": list(sents), "sentences": list(sents.values())},
          "supporting_facts": {"title": ["Alpha", "Beta"], "sent_id": [1, 1]}}
    item = {"question": ex["question"], "answer": ex["answer"], "paras": [(t, "".join(v)) for t, v in sents.items()]}
    pool = [(f"Other {i}", f"Filler text number {i}. Carol Smith is also a painter.") for i in range(40)]
    c, q, pre, a, _ = data.make_qa(item, pool, [20] * len(pool), 600, random.Random(0), tok)
    hs = {"id": "hp-0", "context": c, "query": q}
    sp = hotpot_spans.spans_for(hs, ex)
    assert sorted(c[b:e] for b, e in sp["gold_sp"]) == ["It lies on the river Zed.", "Its mayor is Carol Smith. "], sp
    assert sorted(c[b:e] for b, e in sp["gold_para"]) == sorted(["".join(sents["Alpha"]), "".join(sents["Beta"])])
    assert len(sp["gold_ans"]) == 1 + sum("Carol Smith" in p for _, p in pool if p in c)
    assert hotpot_spans.question(hs) == ex["question"]
    print("hotpot spans ok:", {k: len(v) for k, v in sp.items()})

    # BABILong: the bAbI replay finds the supporting facts, make_babilong places them and records their spans
    story = ["Mary went to the kitchen.", "John picked up the football there.", "Mary got the apple there.",
             "John travelled to the office.", "Mary moved to the garden.", "John dropped the football.",
             "John went to the bathroom.", "Mary journeyed to the hallway."]
    assert babi.replay(story, "Where is John?") == ("bathroom", [6])
    assert babi.replay(story, "Where is the football?") == ("office", [3, 5])
    assert babi.replay(story, "Where is the apple?") == ("hallway", [2, 7])
    assert babi.replay(story, "Where was the apple before the hallway?") == ("garden", [2, 4, 7])
    item = {"sents": story, "question": "Where was the apple before the hallway?", "answer": "garden",
            "support": [2, 4, 7]}
    paras = data.noise_paragraphs(200)
    c, q, pre, a, _, extra = data.make_babilong(item, paras, [20] * len(paras), 1500, random.Random(0))
    assert [c[b:e] for b, e in extra["evidence"]] == [story[i] for i in item["support"]], extra
    pos = [c.index(x) for x in story]
    assert pos == sorted(pos) and a == ["garden"] and "hallway" not in extra["distractors"]
    bl = {"task": "babilong_qa3", "answers": a, **extra}
    assert data.score(bl, " garden.") == 1 and data.score(bl, " kitchen or garden") == 0 and data.score(bl, "hallway") == 0
    story_sp = hotpot_spans.babilong_story({"context": c})
    assert [c[b:e] for b, e in story_sp] == story, story_sp
    print("babilong ok")

    # gold_* policies through the oracle, on the vartrack samples: their real chain spans (gold_sp, gold_ans), plus a
    # made-up gold_para
    vt = [json.loads(line) for pth in sorted(glob.glob(os.path.join(tmp, "ruler_vartrack_*.jsonl"))) for line in open(pth)]
    fake = {}
    for x in vt:
        vs = hotpot_spans.vartrack_spans(x)
        lines_vt = [x["context"][b:e] for b, e in vs["gold_sp"]]
        assert len(lines_vt) == 5 and all(t.startswith("VAR ") and t.endswith(".") for t in lines_vt), lines_vt
        assert sum(t.split()[3].rstrip(".").isdigit() for t in lines_vt) == 1, lines_vt
        assert len(vs["gold_ans"]) >= 9, vs  # every name is assigned once and (all but the last) read once
        fake[x["id"]] = {**vs, "gold_para": [[0, 400]]}
    with open(os.path.join(tmp, "spans.json"), "w") as f:
        json.dump(fake, f)
    with open(os.path.join(tmp, "spans_stale.json"), "w") as f:  # a spans file without gold_para: refused up front
        json.dump({k: {n: v[n] for n in ("gold_sp", "gold_ans")} for k, v in fake.items()}, f)
    sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", os.path.join(tmp, "stale"),
                "--device", DEVICE, "--window", "1", "--no_stats", "--spans", os.path.join(tmp, "spans_stale.json"),
                "--budgets", "64", "--policies", "gold_para:only"]
    try:
        oracle.main()
        raise AssertionError("stale spans file accepted")
    except SystemExit as e:
        assert "no gold_para spans" in str(e), e
    out6 = os.path.join(tmp, "gold")
    gp = ["gold_sp", "gold_sp:only", "gold_sp:only:s4", "gold_para", "gold_para:only", "gold_ans", "from_layer:3:g16"]
    sys.argv = ["oracle", "--data", os.path.join(tmp, "ruler_vartrack_*.jsonl"), "--out", out6, "--device", DEVICE,
                "--window", "1", "--no_stats", "--spans", os.path.join(tmp, "spans.json"), "--budgets", "64", "256",
                "--policies", *gp]
    oracle.main()
    with open(os.path.join(out6, "shard0.jsonl")) as f:
        gl = [json.loads(line) for line in f]
    assert len(gl) == 2 * (1 + 2 * len(gp)), len(gl)
    for x in gl:
        for name in ("gold_sp", "gold_para"):  # :only keeps exactly the evidence tokens, cut at the budget
            if x["policy"] == f"{name}:only":
                assert round(x["attended"] * x["ctx_tokens"]) == min(x["budget"], x[f"{name}_tokens"]) > 0, x
        if x["policy"] == "gold_sp:only:s4":  # plus the first 4 tokens (the sink), inside the budget
            assert round(x["attended"] * x["ctx_tokens"]) == 4 + min(x["budget"] - 4, x["gold_sp_tokens"]), x
        if x["policy"] == "gold_sp":
            assert abs(x["attended"] - x["budget"] / x["ctx_tokens"]) < 1e-6, x
    print("gold policies ok")

    for x in lines:
        print(f"  {x['policy']:22s} attended {x['attended']:.3f}")
    print("token-level ok")
    print("e2e ok")


if __name__ == "__main__":
    main()
