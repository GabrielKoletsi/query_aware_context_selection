"""LongMemEval (Wu et al., 2024) as a held-out evaluation set: a user's real-looking chat history with an assistant (about
50 sessions, ~115k tokens in the S split) and a question about something said in it. Never trained on.

    HF_HOME=$PWD/.hf_cache python -m qkvsel.lmedata --download_only     # login node
    python -m qkvsel.lmedata --out data/lme                              # <task>_<length>.jsonl + spans.json

Each question becomes one sample per --lengths entry: the sessions in date order ("Session k (date):", then
"User: ..." / "Assistant: ..." lines), non-evidence sessions dropped at random until the context fits. Evidence = the
turns LongMemEval marks has_answer (the user's statement, and the assistant turn that repeats it). The query gives the
question's date (temporal questions count from it).

Tasks (LongMemEval question types): lme_ssu single-session-user, lme_ssa single-session-assistant, lme_ms
multi-session (counting / aggregating over sessions), lme_ku knowledge-update (the latest of several values), lme_tr
temporal-reasoning. Left out: single-session-preference (rubric answers) and the abstention questions (no evidence).

Scoring: `answers` holds short answer keys when the gold answer is short ("Target", "3" / "three", "7 days" / "8 days");
`keyed` says so. Long gold answers (orderings, sentences) have no reliable substring: run qkvsel.judge on the oracle
run, which asks a judge model whether each prediction matches the full answer (`answer_full`), as LongMemEval does.
"""
import argparse
import json
import os
import random
import re

from qkvsel import data

LME = ("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json")
TASKS = {"single-session-user": "lme_ssu", "single-session-assistant": "lme_ssa", "multi-session": "lme_ms",
         "knowledge-update": "lme_ku", "temporal-reasoning": "lme_tr"}
INTRO = ("Below is a user's chat history with an AI assistant, over many sessions, each with its date. Answer the "
         "question about it. Answer briefly, in a few words.\n\n")
NUMS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def load(path=None):
    """The questions kept (see the module docstring), as LongMemEval items."""
    with open(path or data.hub_file(LME)) as f:
        items = json.load(f)
    return [x for x in items if x["question_type"] in TASKS and not x["question_id"].endswith("_abs")
            and any(t.get("has_answer") for s in x["haystack_sessions"] for t in s)]


def answer_keys(answer):
    """Short substrings any right prediction contains, or [] when the answer is too long for that (judge only)."""
    a = str(answer).strip()
    m = re.match(r"^(.+?)\.\s+(.+?)\s*\(including the last day\) is also acceptable\.?$", a)
    alts = [m.group(1), m.group(2)] if m else []
    m = re.match(r"^(.+?)\s*\(or (.+?)\)\.?$", a)
    alts = alts or ([m.group(1), m.group(2)] if m else [a])
    out = []
    for x in alts:
        x = x.strip().rstrip(".").strip()
        if not x or len(x.split()) > 5:
            return []
        out.append(x)
        w = x.lower().split()  # "3" <-> "three" (alone or leading, as in "4 days")
        if w[0].isdigit() and int(w[0]) < len(NUMS):
            out.append(" ".join([NUMS[int(w[0])]] + w[1:]))
        elif w[0] in NUMS:
            out.append(" ".join([str(NUMS.index(w[0]))] + w[1:]))
    return list(dict.fromkeys(out))


def turn_line(t):
    return f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content'].strip()}"


def make_lme(item, keep):
    """Context, query and evidence spans from the sessions whose index is in `keep` (in date order)."""
    context, evidence = INTRO, []
    order = sorted(keep, key=lambda i: (item["haystack_dates"][i], i))
    for k, i in enumerate(order):
        context += f"Session {k + 1} ({item['haystack_dates'][i]}):\n"
        for t in item["haystack_sessions"][i]:
            line = turn_line(t)
            if t.get("has_answer"):
                evidence.append([len(context), len(context) + len(line)])
            context += line + "\n"
        context += "\n"
    query = f"\n\nThe current date is {item['question_date']}. Question: {item['question']}"
    return context.rstrip() + "\n", query, evidence


def fit(item, sess_tokens, length, tok, rng):
    """The sessions kept for a target length: all evidence sessions, the others dropped at random until it fits."""
    ev = {i for i, s in enumerate(item["haystack_sessions"]) if any(t.get("has_answer") for t in s)}
    others = [i for i in range(len(sess_tokens)) if i not in ev]
    rng.shuffle(others)
    keep, budget = set(range(len(sess_tokens))), int(length * 0.98) - 200
    while True:
        while others and sum(sess_tokens[i] for i in keep) > budget:
            keep.discard(others.pop())
        c, q, e = make_lme(item, keep)
        nt = data.ctx_tokens(tok, c)
        if nt <= length or not others:
            return c, q, e, nt
        budget -= nt - length + 256


def build(tok, out, lengths, items=None, seed=0, limit=None):
    os.makedirs(out, exist_ok=True)
    items = items if items is not None else load()
    items = items[:limit] if limit else items
    spans, files = {}, {}
    for n, item in enumerate(items):
        texts = ["\n".join(turn_line(t) for t in s) for s in item["haystack_sessions"]]
        sess_tokens = [len(x) + 12 for x in tok(texts, add_special_tokens=False).input_ids]
        task = TASKS[item["question_type"]]
        keys = answer_keys(item["answer"])
        for length in lengths:
            c, q, ev, nt = fit(item, sess_tokens, length, tok, random.Random(f"{seed}-{item['question_id']}-{length}"))
            if nt > length:
                print(f"skip {item['question_id']} @{length}: evidence sessions alone are {nt} tokens", flush=True)
                continue
            sid = f"lme-{task}-{length}-{item['question_id']}"
            spans[sid] = {"gold_sp": ev}
            path = os.path.join(out, f"{task}_{length}.jsonl")
            if path not in files:
                files[path] = open(path, "w")
            files[path].write(json.dumps({
                "id": sid, "bench": "lme", "task": task, "target_length": length, "ctx_tokens": nt, "context": c,
                "query": q, "answer_prefix": "Answer:", "answers": keys or [str(item["answer"])], "keyed": bool(keys),
                "answer_full": str(item["answer"]), "question_type": item["question_type"],
                "question_id": item["question_id"], "question": item["question"], "max_new_tokens": 64,
                "evidence": ev}) + "\n")
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(items)}", flush=True)
    for path, f in sorted(files.items()):
        f.close()
        print(f"wrote {path}")
    with open(os.path.join(out, "spans.json"), "w") as f:
        json.dump(spans, f)
    print(f"wrote {os.path.join(out, 'spans.json')}: {len(spans)} samples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/lme")
    ap.add_argument("--lengths", type=int, nargs="+", default=[65536, 131072])
    ap.add_argument("--file", default=None, help="a local longmemeval_s_cleaned.json (default: the hub copy)")
    ap.add_argument("--limit", type=int, default=None, help="first n questions (a quick look)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--download_only", action="store_true")
    args = ap.parse_args()
    if args.download_only:
        print(data.hub_file(LME))
        raise SystemExit("cached")
    from transformers import AutoTokenizer
    from qkvsel import model as qmodel
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    items = load(args.file)
    print(f"{len(items)} questions: " + ", ".join(f"{TASKS[t]} {sum(x['question_type'] == t for x in items)}"
                                                   for t in TASKS), flush=True)
    build(tok, args.out, args.lengths, items, args.seed, args.limit)


if __name__ == "__main__":
    main()
