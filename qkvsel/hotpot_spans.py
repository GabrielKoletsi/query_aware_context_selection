"""Where the known evidence sits in our hotpot, vartrack and BABILong contexts, for the gold_* control policies.

    python -m qkvsel.hotpot_spans            # login node (reads the cached HotpotQA parquet); -> data/big/spans.json

The data files do not store which documents are the question's own. Each hotpot sample is matched to its HotpotQA
validation item by the question, and three sets of character spans in sample["context"] are written per sample id:
    gold_sp    the supporting-fact sentences (HotpotQA's annotation; usually 2-4 sentences in the 2 gold paragraphs)
    gold_para  the 2 gold paragraphs whole
    gold_ans   every occurrence of the gold answer string anywhere in the context (the answer-copying control)
Vartrack samples get gold_sp = the 5 assignment lines of the chain ("VAR ABCDE = 12345." ...) and gold_ans = every
mention of the 5 variable names (the chain, plus any accidental match in the haystack). BABILong samples get gold_sp =
their supporting facts (stored in the sample at build time from the bAbI replay, qkvsel.babi) and gold_para = every
sentence of the story (the facts the question needs plus the story's own distractors, without the haystack).
oracle.py --spans <file> turns them into per-token indicators; the policies are in selection.py (GOLD).
"""
import argparse
import glob
import json
import os
import re

import numpy as np

from qkvsel import data


def question(sample):
    return sample["query"].split("Question: ", 1)[1]


def spans_for(sample, ex):
    """{name: [[start, end], ...]} character spans in sample["context"] from the HotpotQA item ex."""
    ctx = sample["context"]
    titles = list(ex["context"]["title"])
    paras = {}
    for title in dict.fromkeys(ex["supporting_facts"]["title"]):
        m = re.search(rf"Document \d+:\n{re.escape(title)}\n", ctx)
        if m is None:
            raise ValueError(f"{sample['id']}: gold document {title!r} not in the context")
        sents = list(ex["context"]["sentences"][titles.index(title)])
        text = "".join(sents)
        assert ctx[m.end(): m.end() + len(text)] == text, (sample["id"], title)
        starts = np.cumsum([0] + [len(s) for s in sents]) + m.end()
        paras[title] = (starts, len(sents))
    sp = []
    for title, sid in zip(ex["supporting_facts"]["title"], ex["supporting_facts"]["sent_id"]):
        starts, n = paras[title]
        if 0 <= sid < n:  # a few HotpotQA annotations point past the paragraph
            sp.append([int(starts[sid]), int(starts[sid + 1])])
    para = [[int(st[0]), int(st[-1])] for st, _ in paras.values()]
    ans = [[m.start(), m.end()] for m in re.finditer(re.escape(ex["answer"]), ctx, flags=re.IGNORECASE)]
    return {"gold_sp": sorted(sp), "gold_para": sorted(para), "gold_ans": ans}


def vartrack_spans(sample):
    ctx = sample["context"]
    sp = []
    for name in sample["answers"]:
        ms = list(re.finditer(rf"VAR {name} = (?:VAR [A-Z]+|\d+)\.", ctx))
        if len(ms) != 1:
            raise ValueError(f"{sample['id']}: {len(ms)} assignment lines for {name}")
        sp.append([ms[0].start(), ms[0].end()])
    ans = sorted([m.start(), m.end()] for name in sample["answers"] for m in re.finditer(rf"\b{name}\b", ctx))
    return {"gold_sp": sorted(sp), "gold_ans": ans}


def babilong_story(sample):
    """Spans of every bAbI story sentence in a BABILong context: the paragraphs a bAbI sentence pattern matches (the
    WikiText haystack paragraphs are longer than 300 characters and never do)."""
    from qkvsel.babi import DROP, MOVE, TAKE
    ctx = sample["context"]
    out = []
    for m in re.finditer(r"[^\n]+", ctx):
        t = m.group(0)
        if MOVE.match(t) or TAKE.match(t) or DROP.match(t):
            out.append([m.start(), m.end()])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/big/ruler_qa_hotpot_*.jsonl", "data/ruler_qa_hotpot_*.jsonl",
                                                  "data/big/ruler_vartrack_*.jsonl", "data/ruler_vartrack_*.jsonl",
                                                  "data/big/ruler_babilong_*.jsonl", "data/ruler_babilong_*.jsonl"])
    ap.add_argument("--out", default="data/big/spans.json")
    args = ap.parse_args()
    paths = sorted({p for pat in args.data for p in glob.glob(pat)})
    if not paths:
        raise SystemExit(f"no data files match {args.data}")
    samples = data.load_samples(paths)
    by_q = {}  # (split, question) -> HotpotQA item
    cols = ["question", "answer", "context", "supporting_facts"]
    for split, spec in (("validation", data.HOTPOT), ("train", data.HOTPOT_TRAIN)):
        if any(s["task"] == "qa_hotpot" and "evidence" not in s and s.get("split", "validation") == split
               for s in samples):
            by_q.update({(split, ex["question"]): ex for ex in data.read_parquet(spec, cols)})
    out = {}
    inside = lambda a, spans: any(x <= a[0] and a[1] <= y for x, y in spans)  # noqa: E731
    for task in sorted({s["task"] for s in samples}):
        if all("evidence" in s for s in samples if s["task"] == task) and not task.startswith("babilong"):
            for s in samples:  # built with its evidence spans (qkvsel.igdata)
                if s["task"] == task:
                    out[s["id"]] = {"gold_sp": s["evidence"]}
            continue
        if task.startswith("babilong"):
            n_story = []
            for s in samples:
                if s["task"] == task:
                    story = babilong_story(s)
                    assert all(e in story for e in s["evidence"]), s["id"]
                    out[s["id"]] = {"gold_sp": s["evidence"], "gold_para": story}
                    n_story.append(len(story))
            print(f"{task}: {len(n_story)} samples, supporting facts from the data file; story sentences per sample "
                  f"{np.mean(n_story):.0f} (max {max(n_story)})")
            continue
        if task not in ("qa_hotpot", "vartrack"):
            continue
        n, n_ans_in_sp, n_ans_outside = 0, 0, 0
        for s in samples:
            if s["task"] != task:
                continue
            sp = (spans_for(s, by_q[s.get("split", "validation"), question(s)]) if task == "qa_hotpot"
                  else vartrack_spans(s))
            out[s["id"]] = sp
            n += 1
            n_ans_in_sp += any(inside(a, sp["gold_sp"]) for a in sp["gold_ans"])
            n_ans_outside += any(not inside(a, sp.get("gold_para", sp["gold_sp"])) for a in sp["gold_ans"])
        vals = [out[s["id"]] for s in samples if s["task"] == task]
        chars = {k: np.mean([sum(e - b for b, e in v[k]) for v in vals]) for k in vals[0]}
        print(f"{task}: {n} samples; mean characters per sample: " + ", ".join(f"{k} {c:.0f}" for k, c in chars.items()))
        print(f"  answer string inside the evidence: {n_ans_in_sp / n:.0%}; also somewhere outside "
              f"{'the gold paragraphs' if task == 'qa_hotpot' else 'the chain'}: {n_ans_outside / n:.0%}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
