"""Overlap between the selector training data (qkvsel.igdata) and an evaluation set: could a trained selector score
well on the evaluation questions by memory rather than by reading?

    python -m qkvsel.leakcheck --train "data/igtrain/igtrain_*.jsonl" --eval "data/big/ruler_qa_hotpot_*.jsonl" \
        --eval_spans data/big/spans.json

Reports, over the evaluation samples:
    questions     evaluation questions that are also training questions (normalized text)
    gold in ev    evaluation evidence sentences (gold_sp) that are evidence of some training sample: the selector was
                  trained to pick that very sentence (for another question, or the same one)
    gold in ctx   evaluation evidence sentences that appear anywhere in a training context (seen, maybe as a distractor)
    all gold ev   evaluation samples whose evidence sentences were *all* training evidence
HotpotQA's train and validation questions are disjoint, but they share Wikipedia, so some paragraphs recur; the
evaluation set is clean if gold in ev is small and the selector's gains do not concentrate on those samples (run27:
compare the samples with and without seen evidence).
"""
import argparse
import glob
import hashlib
import json
import re

from qkvsel import data

_SENT = re.compile(r"[.!?][\"')\]]*\s+|\n+")


def key(text):
    t = " ".join(text.lower().split())
    return hashlib.blake2b(t.encode(), digest_size=8).digest() if len(t) >= 20 else None  # skip titles / fragments


def sentences(context):
    out, b = [], 0
    for m in _SENT.finditer(context):
        out.append(context[b: m.end()])
        b = m.end()
    out.append(context[b:])
    return out


def question(sample):
    q = sample["query"]
    return data.normalize(q.split("Question:", 1)[1].strip() if "Question:" in q else q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--eval_spans", required=True, help="spans.json of the evaluation set (gold_sp)")
    ap.add_argument("--out", default=None, help="json with the ids of evaluation samples whose evidence was seen")
    args = ap.parse_args()
    paths = lambda gs: sorted({p for g in gs for p in glob.glob(g)})  # noqa: E731
    train_q, train_ev, train_ctx, n_train = set(), set(), set(), 0
    for p in paths(args.train):
        with open(p) as f:
            for line in f:
                s = json.loads(line)
                n_train += 1
                train_q.add(question(s))
                for b, e in s.get("evidence") or []:
                    k = key(s["context"][b:e])
                    if k:
                        train_ev.add(k)
                train_ctx.update(k for k in map(key, sentences(s["context"])) if k)
    print(f"{n_train} training samples: {len(train_q)} questions, {len(train_ev)} evidence sentences, "
          f"{len(train_ctx)} distinct context sentences", flush=True)
    with open(args.eval_spans) as f:
        spans = json.load(f)
    rows, seen_ids = {}, {}
    for s in data.load_samples(paths(args.eval)):
        gold = [key(s["context"][b:e]) for b, e in (spans.get(s["id"]) or {}).get("gold_sp", [])]
        gold = [k for k in gold if k]
        r = rows.setdefault(s["task"] + f"@{s['target_length']}", {"n": 0, "q": 0, "gold": 0, "ev": 0, "ctx": 0,
                                                                    "all_ev": 0})
        r["n"] += 1
        r["q"] += question(s) in train_q
        r["gold"] += len(gold)
        ev = sum(k in train_ev for k in gold)
        r["ev"] += ev
        r["ctx"] += sum(k in train_ctx for k in gold)
        r["all_ev"] += bool(gold) and ev == len(gold)
        seen_ids[s["id"]] = ev / len(gold) if gold else None
    for name, r in sorted(rows.items()):
        g = max(r["gold"], 1)
        print(f"{name}: {r['n']} samples | questions {r['q']} | gold sentences {r['gold']}: in training evidence "
              f"{100 * r['ev'] / g:.1f}%, in training contexts {100 * r['ctx'] / g:.1f}% | samples with all gold "
              f"seen as evidence {r['all_ev']}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(seen_ids, f)
        print(f"wrote {args.out} (share of each evaluation sample's evidence that was training evidence)")


if __name__ == "__main__":
    main()
