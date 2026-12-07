"""qkvsel.serve without a GPU or vLLM: the prompts step with BM25 on fake LongMemEval items, then the run step with a
fake engine (canned answers and judge logprobs), and paired on what it writes.

    python tests/serve_tiny.py
"""
import glob
import json
import os
import sys
import tempfile
from types import SimpleNamespace as NS

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lme_tiny import fake_item  # noqa: E402

from qkvsel import data, lmedata, model as qmodel, paired, serve  # noqa: E402


class FakeLLM:
    """Answers with the sample's answer when the prompt holds it, else 'unknown'; judges 'yes' iff the response
    contains the correct answer."""

    def __init__(self, tok):
        self.tok, self.calls, self.resets = tok, [], 0

    def reset_prefix_cache(self):
        self.resets += 1

    def get_tokenizer(self):
        return self.tok

    def generate(self, prompts, params):
        self.calls.append(len(prompts))
        outs = []
        for p in prompts:
            if isinstance(p, dict):  # token ids (the warm arm)
                p = self.tok.decode(p["prompt_token_ids"])
            if "Is the response correct?" in p:
                a = p.split("Correct answer: ", 1)[1].split("\n", 1)[0]
                r = p.split("Response: ", 1)[1].split("\n", 1)[0]
                yes = a in r
                lps = {1: NS(logprob=-0.1 if yes else -3.0, decoded_token="yes"),
                       2: NS(logprob=-3.0 if yes else -0.1, decoded_token=" No")}
                outs.append(NS(prompt_token_ids=[0], outputs=[NS(text="yes", token_ids=[1], logprobs=[lps])]))
                continue
            ans = next((w.rstrip(".") for w in p.split() if w.startswith("Target")), "unknown")
            outs.append(NS(prompt_token_ids=self.tok(p).input_ids,
                           outputs=[NS(text=f" {ans}", token_ids=[0] * 4, logprobs=None)]))
        return outs


def main():
    assert (serve.USER, serve.ASSISTANT) == (qmodel.USER, qmodel.ASSISTANT)
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    tmp = tempfile.mkdtemp()
    items = [fake_item(k, "single-session-user", f"Target{k}") for k in range(3)]
    items.append(fake_item(3, "temporal-reasoning", "First the museum, then the zoo, and lastly the beach trip."))
    lmedata.build(tok, tmp, [1024], items)
    files = os.path.join(tmp, "lme_*.jsonl")
    spans = os.path.join(tmp, "spans.json")
    pr = os.path.join(tmp, "p.jsonl")
    serve.main(["prompts", "--data", files, "--spans", spans, "--scorer", "bm=bm25", "--cp", "0.9", "--budget", "256",
                "--device", "cpu", "--out", pr])
    serve.main(["prompts", "--data", files, "--spans", spans, "--scorer", "bm=bm25", "--out", pr, "--device", "cpu"])
    rows = [json.loads(x) for x in open(pr)]
    assert len(rows) == 4, len(rows)  # the second call resumes: nothing added
    samples = serve.load_data([files])
    for r in rows:
        s = samples[r["id"]]
        assert set(r["arms"]) == {"score_bm:sent:s4:cp0.9@renum", "gold_sp:only:s4@renum"}, r["arms"].keys()
        ev = s["context"][s["evidence"][0][0]: s["evidence"][0][1]]
        assert ev in r["arms"]["gold_sp:only:s4@renum"]["text"], r["arms"]["gold_sp:only:s4@renum"]["text"][:200]
        assert r["arms"]["score_bm:sent:s4:cp0.9@renum"]["kept"] <= 256
        # the reader's prompt is the oracle's: chat header, the kept text, the query, the assistant turn
        full = serve.make_prompt(tok, s["context"], s)
        assert full == qmodel.USER + s["context"] + s["query"] + qmodel.ASSISTANT + s["answer_prefix"]

    llm = FakeLLM(tok)
    out = os.path.join(tmp, "big")
    serve.main(["run", "--prompts", pr, "--data", files, "--model", "fake", "--out", out, "--judge",
                "--throughput", "2", "--out_tokens", "4", "--max_model_len", "0"], llm=llm, sampling=lambda **k: k)
    lines = [json.loads(x) for x in open(os.path.join(out, "shard0.jsonl"))]
    assert len(lines) == 12 and lines[-1]["policy"] == "full", len(lines)
    by = {(x["id"], x["policy"]): x for x in lines}
    for r in rows[:3]:  # keyed: the answer is in every arm that kept the evidence
        assert by[r["id"], "full"]["score"] == 1 and by[r["id"], "gold_sp:only:s4@renum"]["score"] == 1
    judged = [json.loads(x) for x in open(os.path.join(out + "_judged", "shard0.jsonl"))]
    assert all("score_key" in x for x in judged) and len(judged) == 12
    tr = [x for x in judged if x["task"] == "lme_tr"]
    assert all(x["score"] == 0 for x in tr)  # "unknown" / "TargetN" never contains the long answer
    th = json.load(open(os.path.join(out, "throughput.json")))
    assert th["select_s_mean"] > 0 and th["selector_requests_per_s"] > 0 and "full_warm" not in th
    assert th["pipeline_requests_per_s"] <= th["selector_requests_per_s"]
    # warm: the cold arms reset the cache; full_warm prefills each context's prefix, then times the full prompts
    llm2 = FakeLLM(tok)
    serve.main(["run", "--prompts", pr, "--data", files, "--model", "fake", "--out", out + "_w", "--no_eval", "--warm",
                "--warm_batch", "1", "--throughput", "2", "--out_tokens", "4", "--max_model_len", "0"],
               llm=llm2, sampling=lambda **k: k)
    tw = json.load(open(os.path.join(out + "_w", "throughput.json")))
    fw = tw["full_warm"]
    assert fw["requests"] == 2 and fw["group"] == 1 and fw["prompt_tokens"] == tw["full"]["prompt_tokens"], fw
    assert 0 < fw["cached_prefix_tokens"] < fw["prompt_tokens"] and "speedup_vs_warm" in tw and llm2.resets == 3
    assert llm2.calls == [1, 2, 2, 1, 1, 1, 1], llm2.calls  # warm-up, full, sel, then (prefix, full) per group
    assert th["full"]["requests"] == th["sel"]["requests"] == 2 and th["full"]["prompt_tokens"] > th["sel"]["prompt_tokens"]
    sys.argv = ["paired", out, "--ref", "full", "--data", files]
    paired.main()
    print("serve_tiny OK")


if __name__ == "__main__":
    sys.exit(main())
