"""Training data for a token selector with gold IG targets: questions from several QA sources and synthetic tasks,
each placed in a long context of distractors at mixed lengths, with the evidence the source annotates.

    HF_HOME=$PWD/.hf_cache python -m qkvsel.igdata --download_only      # login node
    python -m qkvsel.igdata --out data/igtrain                         # writes igtrain_<task>_<length>.jsonl + spans.json

Sources (train splits only; the evaluation files come from HotpotQA validation and fresh synthetic samples):
    qa_hotpot     HotpotQA train: 10 paragraphs per question (2 gold), evidence = the supporting-fact sentences
    qa_2wiki      2WikiMultihopQA train (HotpotQA layout): evidence = the supporting-fact sentences
    qa_musique    MuSiQue-Ans train: 20 paragraphs, evidence = the supporting paragraphs (2-4 hops)
    qa_squad      SQuAD train: one paragraph, evidence = the sentence holding the answer
    vartrack, niah_multikey, niah_multivalue: the RULER-style synthetic tasks in wikitext, evidence = the chain / the
                  needles holding the answer (multikey's other keys are distractors)
QA questions sit among documents of other questions of the same source (as qa_hotpot), yes/no answers dropped.
Every sample stores its evidence as character spans of its context ("evidence"), and spans.json maps id ->
{"gold_sp": spans} for oracle.py --spans. Lengths are drawn per source with --weights (default most mass on 16k-64k:
selectors trained at one length transferred badly, run19).
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import re

from qkvsel import data
from qkvsel.data import QA_INSTR

HOTPOT_TRAIN = data.HOTPOT_TRAIN
TWOWIKI = ("framolfese/2WikiMultihopQA", "data/train-00000-of-00002.parquet")
MUSIQUE = ("dgslibisey/MuSiQue", "musique_ans_v1.0_train.jsonl")
SQUAD = ("rajpurkar/squad", "plain_text/train-00000-of-00001.parquet")
SOURCES = {"qa_hotpot": 8000, "qa_2wiki": 6000, "qa_musique": 6000, "qa_squad": 4000, "vartrack": 1500,
           "niah_multikey": 1500, "niah_multivalue": 1000}
LENGTHS = [8192, 16384, 32768, 65536, 131072]
WEIGHTS = [0.15, 0.25, 0.3, 0.2, 0.1]


def join_sents(sents):
    """(text, start offsets of the sentences + end): HotpotQA sentences carry their own leading spaces; joins with a
    space when they do not."""
    sep = "" if all(s[:1].isspace() for s in sents[1:]) else " "
    starts, text = [], ""
    for i, s in enumerate(sents):
        if i and sep:
            text += sep
        starts.append(len(text))
        text += s
    return text, starts + [len(text)]


def hotpot_layout(rows):
    """Items from rows in HotpotQA's layout (question, answer, context{title, sentences}, supporting_facts)."""
    items = []
    for ex in rows:
        if ex["answer"].strip().lower() in ("yes", "no", ""):
            continue
        titles = list(ex["context"]["title"])
        paras, starts = [], []
        for t, sents in zip(titles, ex["context"]["sentences"]):
            text, st = join_sents(list(sents))
            paras.append((t, text))
            starts.append(st)
        sp = []
        for t, sid in zip(ex["supporting_facts"]["title"], ex["supporting_facts"]["sent_id"]):
            if t in titles:
                i = titles.index(t)
                if 0 <= sid < len(starts[i]) - 1:
                    sp.append((i, starts[i][sid], starts[i][sid + 1]))
        if sp:
            items.append({"question": ex["question"], "answers": [ex["answer"]], "paras": paras, "sp": sp})
    return items


def load_musique():
    items = []
    with open(data.hub_file(MUSIQUE)) as f:
        for line in f:
            ex = json.loads(line)
            if not ex.get("answerable", True) or ex["answer"].strip().lower() in ("yes", "no", ""):
                continue
            paras = [(p["title"], p["paragraph_text"]) for p in ex["paragraphs"]]
            sp = [(i, 0, len(p["paragraph_text"])) for i, p in enumerate(ex["paragraphs"]) if p["is_supporting"]]
            items.append({"question": ex["question"], "answers": [ex["answer"]] + list(ex.get("answer_aliases", [])),
                          "paras": paras, "sp": sp})
    return items


def answer_sentence(text, start, length):
    b = text.rfind(". ", 0, start)
    b = 0 if b < 0 else b + 2
    e = text.find(". ", start + length)
    return b, len(text) if e < 0 else e + 1


def load_squad():
    items = []
    for ex in data.read_parquet(SQUAD, ["title", "context", "question", "answers"]):
        a, st = ex["answers"]["text"][0], ex["answers"]["answer_start"][0]
        b, e = answer_sentence(ex["context"], st, len(a))
        items.append({"question": ex["question"], "answers": list(dict.fromkeys(ex["answers"]["text"])),
                      "paras": [(ex["title"].replace("_", " "), ex["context"])], "sp": [(0, b, e)]})
    return items


def load(name):
    if name == "qa_hotpot":
        return hotpot_layout(data.read_parquet(HOTPOT_TRAIN, ["question", "answer", "context", "supporting_facts"]))
    if name == "qa_2wiki":
        return hotpot_layout(data.read_parquet(TWOWIKI, ["question", "answer", "context", "supporting_facts"]))
    if name == "qa_musique":
        return load_musique()
    if name == "qa_squad":
        return load_squad()
    raise ValueError(name)


def make_docs(item, pool, pool_tokens, budget, rng, tok):
    """make_qa's layout (data.py) for any QA item, plus the evidence's character spans in the context."""
    own_tokens = sum(len(tok(f"{t}\n{p}", add_special_tokens=False).input_ids) + 6 for t, p in item["paras"])
    titles = {t for t, _ in item["paras"]}
    docs, total = [("own", i) for i in range(len(item["paras"]))], own_tokens
    tries = 0
    while total < budget and tries < 100 * len(pool):
        tries += 1
        j = rng.randrange(len(pool))
        if pool[j][0] in titles:
            continue
        titles.add(pool[j][0])
        docs.append(("pool", j))
        total += pool_tokens[j] + 6
    rng.shuffle(docs)
    head = f"{QA_INSTR}\n\nThe following are given documents.\n\n"
    parts, pos, starts = [], len(head), {}
    for k, (kind, i) in enumerate(docs):
        t, p = item["paras"][i] if kind == "own" else pool[i]
        prefix = f"Document {k + 1}:\n{t}\n"
        if kind == "own":
            starts[i] = pos + len(prefix)
        parts.append(prefix + p)
        pos += len(prefix) + len(p) + 2
    context = head + "\n\n".join(parts)
    evidence = sorted([starts[i] + b, starts[i] + e] for i, b, e in item["sp"])
    query = f"\n\n{QA_INSTR}\n\nQuestion: {item['question']}"
    return context, query, "Answer:", item["answers"], 32, evidence


def synthetic(task, paras, para_tokens, budget, rng):
    if task == "vartrack":
        c, q, p, a, m = data.make_vartrack(paras, para_tokens, budget, rng)
        ev = []
        for name in a:
            ev += [[x.start(), x.end()] for x in re.finditer(rf"VAR {name} = (?:VAR [A-Z]+|\d+)\.", c)]
    else:
        c, q, p, a, m = data.make_niah(task, paras, para_tokens, budget, rng)
        ev = []
        for v in a:
            ev += [[x.start(), x.end()] for x in re.finditer(rf"One of the special magic numbers for [^\n]*? is: {v}\.", c)]
    return c, q, p, a, m, sorted(ev)


_G = {}  # shared with forked workers


def write_file(job):
    task, length, n, seed, out = job
    tok = _G["tok"]
    path = os.path.join(out, f"igtrain_{task}_{length}.jsonl")
    rng = random.Random(f"{seed}-{task}-{length}")
    items = rng.sample(_G["items"][task], n) if task.startswith("qa_") else None
    spans = {}
    with open(path, "w") as f:
        for i in range(n):
            budget = int(length * 0.98) - 200
            for _ in range(5):
                r = random.Random(f"{seed}-{task}-{length}-{i}")
                if task.startswith("qa_"):
                    c, q, p, a, m, ev = make_docs(items[i], _G["pools"][task], _G["pool_tokens"][task], budget, r, tok)
                else:
                    c, q, p, a, m, ev = synthetic(task, _G["paras"], _G["para_tokens"], budget, r)
                nt = data.ctx_tokens(tok, c)
                if nt <= length:
                    break
                budget -= nt - length + 256
            sid = f"igtrain-{task}-{length}-{i}"
            spans[sid] = {"gold_sp": ev}
            f.write(json.dumps({"id": sid, "bench": "igtrain", "task": task, "split": "igtrain",
                                "target_length": length, "ctx_tokens": nt, "context": c, "query": q,
                                "answer_prefix": p, "answers": a, "max_new_tokens": m, "evidence": ev}) + "\n")
    return path, spans


def allocate(n, weights):
    counts = [int(n * w) for w in weights]
    counts[weights.index(max(weights))] += n - sum(counts)
    return counts


def build(tok, out, sources, lengths, weights, seed=0, pool_items=10000, workers=1, wikitext=None):
    os.makedirs(out, exist_ok=True)
    _G.update(tok=tok, items={}, pools={}, pool_tokens={})
    for task in sources:
        if task.startswith("qa_"):
            items = load(task)
            rng = random.Random(f"{seed}-{task}-pool")
            pool = [p for it in rng.sample(items, min(pool_items, len(items))) for p in it["paras"]]
            _G["items"][task], _G["pools"][task] = items, pool
            _G["pool_tokens"][task] = [len(x) + 2 for x in tok([f"{t}\n{p}" for t, p in pool],
                                                               add_special_tokens=False).input_ids]
            print(f"{task}: {len(items)} questions, pool of {len(pool)} paragraphs", flush=True)
    if any(not t.startswith("qa_") for t in sources):
        paras = wikitext if wikitext is not None else data.load_wikitext()
        _G["paras"], _G["para_tokens"] = paras, [len(x) for x in tok(paras, add_special_tokens=False).input_ids]
    jobs = [(task, length, c, seed, out) for task, n in sources.items()
            for length, c in zip(lengths, allocate(n, weights)) if c > 0]
    spans = {}
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            results = pool.map(write_file, jobs)
    else:
        results = [write_file(j) for j in jobs]
    for path, sp in results:
        spans.update(sp)
        print(f"wrote {path}")
    with open(os.path.join(out, "spans.json"), "w") as f:
        json.dump(spans, f)
    print(f"wrote {os.path.join(out, 'spans.json')}: {len(spans)} samples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/igtrain")
    ap.add_argument("--sources", nargs="+", default=[f"{k}={v}" for k, v in SOURCES.items()],
                    help="task=n_samples (spread over the lengths by --weights)")
    ap.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    ap.add_argument("--weights", type=float, nargs="+", default=WEIGHTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--download_only", action="store_true")
    args = ap.parse_args()
    if args.download_only:
        for spec in (HOTPOT_TRAIN, TWOWIKI, MUSIQUE, SQUAD, data.WIKITEXT):
            print(data.hub_file(spec))
        raise SystemExit("cached")
    assert len(args.lengths) == len(args.weights)
    from transformers import AutoTokenizer
    from qkvsel import model as qmodel
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    sources = {k: int(v) for k, v in (s.split("=") for s in args.sources)}
    w = [x / sum(args.weights) for x in args.weights]
    build(tok, args.out, sources, args.lengths, w, args.seed, workers=args.workers)


if __name__ == "__main__":
    main()
