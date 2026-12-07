"""LongMemEval plumbing without downloads: answer keys and their scoring, the builder on fake items (sessions in date
order, evidence spans, sessions dropped to fit), then oracle -> judge -> paired with the tiny random model.

    python tests/lme_tiny.py
"""
import glob
import json
import os
import sys
import tempfile

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_test import DEVICE, tiny_runner  # noqa: E402

from qkvsel import data, judge, lmedata, model as qmodel, oracle, paired  # noqa: E402


def fake_item(k, qtype, answer):
    sessions, dates = [], []
    for i in range(12):
        turns = [{"role": "user", "content": f"Filler question {i} about cooking pasta and the weather. " * 8},
                 {"role": "assistant", "content": f"Filler reply {i} with a long list of generic tips. " * 8}]
        if i == 7:  # the evidence session
            turns.append({"role": "user", "content": f"By the way, my answer is {answer}.", "has_answer": True})
        sessions.append(turns)
        dates.append(f"2023/05/{20 - i:02d} (Sat) 10:00")  # listed newest first: the builder sorts by date
    return {"question_id": f"q{k}", "question_type": qtype, "question": "What is my answer?", "answer": answer,
            "question_date": "2023/06/01 (Thu) 09:00", "haystack_dates": dates, "haystack_sessions": sessions,
            "haystack_session_ids": [f"s{i}" for i in range(12)], "answer_session_ids": ["s7"]}


def main():
    # 1. answer keys
    K = lmedata.answer_keys
    assert K("7 days. 8 days (including the last day) is also acceptable.") == ["7 days", "seven days", "8 days",
                                                                                 "eight days"], K("7 days. 8 days")
    assert K("25 minutes and 50 seconds (or 25:50)") == ["25 minutes and 50 seconds", "25:50"]
    assert K("four") == ["four", "4"] and K("Yes.") == ["Yes"] and K("$400,000") == ["$400,000"]
    assert K("First, I helped my friend prepare the nursery, then I helped my cousin.") == []
    s = {"task": "lme_ms", "answers": K("4"), "keyed": True}
    assert data.score(s, "Four items.") == 1 and data.score(s, "On 2023/12/14 you had 3.") == 0
    assert data.score({**s, "keyed": False}, "4") == 0  # long answers: the judge decides

    # 2. the builder: date order, evidence spans, fitting by dropping non-evidence sessions
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    items = [fake_item(0, "single-session-user", "Target"), fake_item(1, "knowledge-update", "four"),
             fake_item(2, "temporal-reasoning", "First the museum, then the zoo, and lastly the beach trip.")]
    items.append({**fake_item(3, "single-session-preference", "x"), "question_id": "q3"})
    items.append({**fake_item(4, "multi-session", "3"), "question_id": "q4_abs"})
    kept = [x for x in items if x["question_type"] in lmedata.TASKS and not x["question_id"].endswith("_abs")]
    assert len(kept) == 3
    tmp = tempfile.mkdtemp()
    lmedata.build(tok, tmp, [1024, 4096], kept)
    samples = data.load_samples(glob.glob(os.path.join(tmp, "lme_*.jsonl")))
    spans = json.load(open(os.path.join(tmp, "spans.json")))
    assert len(samples) == 6 and set(spans) == {x["id"] for x in samples}, len(samples)
    for x in samples:
        assert x["ctx_tokens"] <= x["target_length"], (x["id"], x["ctx_tokens"])
        assert [x["context"][b:e] for b, e in x["evidence"]] == [f"User: By the way, my answer is {x['answer_full']}."]
        dates = [line.split("(", 1)[1] for line in x["context"].splitlines() if line.startswith("Session ")]
        assert dates == sorted(dates), dates
        n = len(dates)
        assert (n < 12) == (x["target_length"] == 1024), (x["id"], n)
    assert {x["task"]: x["keyed"] for x in samples} == {"lme_ssu": True, "lme_ku": True, "lme_tr": False}

    # 3. oracle -> judge -> paired on the tiny model
    runner = tiny_runner()
    qmodel.load = lambda *a, **k: runner
    out = os.path.join(tmp, "run")
    sys.argv = ["oracle", "--data", os.path.join(tmp, "lme_*_1024.jsonl"), "--out", out, "--budgets", "256",
                "--device", DEVICE, "--window", "1", "--no_stats", "--no_gold", "--compress", "renum",
                "--spans", os.path.join(tmp, "spans.json"), "--policies", "gold_sp:only:s4"]
    oracle.main()
    sys.argv = ["judge", out, "--data", os.path.join(tmp, "lme_*.jsonl"), "--device", DEVICE]
    judge.main()
    with open(os.path.join(out + "_judged", "shard0.jsonl")) as f:
        lines = [json.loads(line) for line in f]
    assert lines and all("score_key" in x and x["score"] in (0.0, 1.0) for x in lines)
    sys.argv = ["paired", out + "_judged", "--ref", "full"]
    paired.main()
    print("lme_tiny OK")


if __name__ == "__main__":
    sys.exit(main())
