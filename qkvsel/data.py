"""Benchmarks: RULER-style synthetic tasks at fixed context lengths, and LongBench v2 (multiple choice).

    python -m qkvsel.data --download_only                          # login node: fill the HF cache
    python -m qkvsel.data --lengths 32768 65536 131072 --n 50     # build the jsonl files

writes data/ruler_<task>_<length>.jsonl and data/longbench_v2.jsonl. Each line is one sample:
    context        text cached once (the part that gets windowed)
    query          question text after the context
    answer_prefix  start of the assistant's answer (thinking disabled)
    answers        gold strings (generative tasks) / answer letter (multiple choice)
    ctx_tokens     tokens in the cached context, including the chat-template prefix

RULER-style tasks (after RULER, Hsieh et al. 2024), haystack = WikiText-103 paragraphs:
    niah_single      one key -> 7-digit number
    niah_multikey    four keys, asked for one (the other three are distractors)
    niah_multivalue  one key with four numbers, asked for all of them
    vartrack         a 4-hop chain VAR A = n, VAR B = VAR A, ...; asked for every variable equal to n
    qa_hotpot        a HotpotQA question, its 10 paragraphs (2 gold) among paragraphs from other questions
    babilong_qa1-3   BABILong-style (Kuratov et al. 2024): a bAbI test story (qa1-qa3: 1-3 supporting facts among up to
                     ~230 sentences about people moving and carrying objects) spread in order through the haystack;
                     the sample stores the supporting facts' character spans ("evidence") from the bAbI replay
"""
import argparse
import json
import os
import random
import re
import string

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
TASKS = ["niah_single", "niah_multikey", "niah_multivalue", "vartrack", "qa_hotpot"]
BABILONG = ["babilong_qa1", "babilong_qa2", "babilong_qa3"]  # built only when asked for (--tasks)

ADJ = ["amber", "brisk", "calm", "dusty", "eager", "faint", "gentle", "hollow", "icy", "jolly", "keen", "lofty",
       "mellow", "nimble", "odd", "pale", "quiet", "rapid", "silent", "tidy", "vivid", "wary", "young", "zesty"]
NOUN = ["anchor", "barn", "canyon", "dune", "ember", "falcon", "garden", "harbor", "island", "jungle", "kettle",
        "lantern", "meadow", "nectar", "orchard", "pebble", "quarry", "river", "saddle", "tunnel", "valley", "willow"]

NIAH_INTRO = ("Some special magic numbers are hidden within the following text. Make sure to memorize it. "
              "I will quiz you about the numbers afterwards.\n\n")
VT_INTRO = "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
BL_INTRO = ("I will give you context with the facts about positions of different persons hidden in some random text "
            "and a question. You need to answer the question based only on the information from the facts.\n\n")
BL_LOCATIONS = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
QA_INSTR = "Answer the question based on the given documents. Only give me the answer and do not output any other words."


# ------------------------------------------------------------------------------------------------ scoring

def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

# qkvsel.judge / qkvsel.serve: does a prediction give the gold answer (LongMemEval's question, as it scores)
JUDGE_PROMPT = ("I will give you a question about a user's chat history, the correct answer, and a response from a model. "
                "Answer yes if the response contains the correct answer or an equivalent one, and no otherwise. If the "
                "response gives only part of the correct answer, or a different answer, answer no.{extra}\n\n"
                "Question: {q}\n\nCorrect answer: {a}\n\nResponse: {r}\n\nIs the response correct? Answer yes or no only.")
JUDGE_EXTRA = {"lme_tr": " Do not penalize an off-by-one error in a number of days, weeks or months.",
               "lme_ku": " If the response also mentions earlier information, it is still correct as long as its final "
                         "answer is the correct answer."}


def score(sample, pred):
    """Generative tasks: fraction of gold items found in the prediction (1/0 for single-answer tasks)."""
    task = sample["task"]
    if task.startswith("babilong"):  # BABILong's rule: the answer, and no other place the story mentions
        p = pred.lower()
        return float(sample["answers"][0] in p and not any(x in p for x in sample["distractors"]))
    if task == "st_track":  # the courier's or parcel's current depot, and no other depot (as BABILong)
        from qkvsel.stdata import DEPOTS
        p = pred.lower()
        a = sample["answers"][0].lower()
        return float(a in p and not any(d.lower() in p for d in DEPOTS if d.lower() != a))
    if task.startswith(("lme_", "lc_", "mem_")):  # LongMemEval, LoCoMo, memdata: a short answer key (whole words);
        # long answers are scored by qkvsel.judge
        p = f" {normalize(pred)} "  # whole words: "4" must not match inside a restated date
        return float(sample.get("keyed", True) and any(f" {normalize(a)} " in p for a in sample["answers"]))
    if task.startswith("qa_"):  # extractive QA: the normalized answer anywhere in the prediction
        p = normalize(pred)
        return float(any(normalize(a) in p for a in sample["answers"]))
    return sum(a.lower() in pred.lower() for a in sample["answers"]) / len(sample["answers"])


def f1(sample, pred):
    """Token F1 of the prediction against the best-matching gold answer (the HotpotQA/SQuAD metric, after normalize):
    partial credit for a right answer in another wording, which the substring score counts as wrong."""
    p = normalize(pred).split()
    best = 0.0
    for a in sample["answers"]:
        g = normalize(a).split()
        common = sum(min(p.count(t), g.count(t)) for t in set(g))
        if common:
            prec, rec = common / len(p), common / len(g)
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def gold_text(sample):
    """The string teacher-forced for the gold log-probability."""
    if sample["task"] in ("niah_multivalue", "vartrack"):
        return " " + ", ".join(sample["answers"]) + "."
    return " " + sample["answers"][0] + ("" if sample["task"].startswith("qa_") else ".")


# ------------------------------------------------------------------------------------------------ RULER-style

# Files are fetched with hf_hub_download and read directly: the `datasets` cache keys differ between the login node
# (online) and offline compute nodes, so a cache filled on one is not found on the other.
WIKITEXT = ("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet")
HOTPOT = ("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet")
HOTPOT_TRAIN = ("hotpotqa/hotpot_qa", "distractor/train-00000-of-00002.parquet")  # ~45k questions, for selector training
LONGBENCH = ("zai-org/LongBench-v2", "data.json")
# The dataset revisions the report's evaluation sets were built from, so a rebuild reads the same files
# (setup.sh checks the built sets against data/SHA256SUMS). Datasets not listed here are read at their latest revision.
REVISIONS = {
    "Salesforce/wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "hotpotqa/hotpot_qa": "1908d6afbbead072334abe2965f91bd2709910ab",
    "xiaowu0162/longmemeval-cleaned": "98d7416c24c778c2fee6e6f3006e7a073259d48f",
}


def hub_file(spec):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(spec[0], spec[1], repo_type="dataset", revision=REVISIONS.get(spec[0]))


def read_parquet(spec, columns=None):
    import pyarrow.parquet as pq
    return pq.read_table(hub_file(spec), columns=columns).to_pylist()


def load_wikitext(max_paragraphs=300_000):
    paras = []
    for line in (r["text"] for r in read_parquet(WIKITEXT, ["text"])):
        line = line.strip()
        if len(line) > 300 and not line.startswith("="):
            paras.append(line)
            if len(paras) >= max_paragraphs:
                break
    return paras


def noise_paragraphs(n=2000):
    """RULER's repeated-noise haystack; only for offline tests."""
    s = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
    return [s] * n


def fill(paras, para_tokens, budget, rng):
    """Consecutive paragraphs from a random start whose token counts add up to about `budget`."""
    start = rng.randrange(len(paras))
    out, total, i = [], 0, start
    while total < budget:
        out.append(paras[i % len(paras)])
        total += para_tokens[i % len(paras)] + 2
        i += 1
    return out


def insert(haystack, needles, rng, ordered=False):
    """Insert needles between paragraphs at uniformly random depths (in order if `ordered`)."""
    pos = [rng.randrange(len(haystack) + 1) for _ in needles]
    if ordered:
        pos.sort()
    out = list(haystack)
    # back to front so earlier positions stay valid; at equal positions the lower index ends up first
    for p, i in sorted(zip(pos, range(len(needles))), reverse=True):
        out.insert(p, needles[i])
    return out


def rand_key(rng, used):
    while True:
        k = f"{rng.choice(ADJ)}-{rng.choice(NOUN)}"
        if k not in used:
            used.add(k)
            return k


def make_niah(task, paras, para_tokens, budget, rng):
    used = set()
    if task == "niah_multivalue":
        key = rand_key(rng, used)
        values = [str(rng.randrange(10**6, 10**7)) for _ in range(4)]
        needles = [f"One of the special magic numbers for {key} is: {v}." for v in values]
        query = f"\n\nWhat are all the special magic numbers for {key} mentioned in the provided text?"
        prefix = f"The special magic numbers for {key} mentioned in the provided text are"
        answers, max_new = values, 64
    else:
        keys = [rand_key(rng, used) for _ in range(1 if task == "niah_single" else 4)]
        values = [str(rng.randrange(10**6, 10**7)) for _ in keys]
        needles = [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys, values)]
        key, answers = keys[0], [values[0]]
        query = f"\n\nWhat is the special magic number for {key} mentioned in the provided text?"
        prefix = f"The special magic number for {key} mentioned in the provided text is"
        max_new = 24
    hay = insert(fill(paras, para_tokens, budget, rng), needles, rng)
    return NIAH_INTRO + "\n\n".join(hay), query, prefix, answers, max_new


def make_vartrack(paras, para_tokens, budget, rng):
    names = set()
    while len(names) < 5:
        names.add("".join(rng.choice(string.ascii_uppercase) for _ in range(5)))
    names = list(names)
    value = str(rng.randrange(10**4, 10**5))
    chain = [f"VAR {names[0]} = {value}."] + [f"VAR {names[i]} = VAR {names[i - 1]}." for i in range(1, 5)]
    hay = insert(fill(paras, para_tokens, budget, rng), chain, rng, ordered=True)
    query = f"\n\nQuestion: Find all variables that are assigned the value {value} in the text above."
    prefix = (f"Answer: According to the chain(s) of variable assignment in the text above, 5 variables are "
              f"assigned the value {value}, they are:")
    return VT_INTRO + "\n\n".join(hay), query, prefix, names, 48


def make_babilong(item, paras, para_tokens, budget, rng):
    """The story's sentences in order between haystack paragraphs; the supporting facts' spans in the context."""
    hay = insert(fill(paras, para_tokens, budget, rng), [(i,) for i in range(len(item["sents"]))], rng, ordered=True)
    context, evidence = BL_INTRO + "<context>\n", []
    for k, x in enumerate(hay):
        if k:
            context += "\n\n"
        if isinstance(x, tuple):
            if x[0] in item["support"]:
                evidence.append([len(context), len(context) + len(item["sents"][x[0]])])
            x = item["sents"][x[0]]
        context += x
    context += "\n</context>"
    query = f"\n\nQuestion: {item['question']} Answer with one word: the location."
    asked = re.findall(r"before the (\w+)", item["question"])
    distractors = [x for x in BL_LOCATIONS if x != item["answer"] and x not in asked]
    return context, query, "Answer:", [item["answer"]], 16, {"evidence": evidence, "distractors": distractors}


def load_hotpot(spec=HOTPOT):
    items = []
    for ex in read_parquet(spec, ["question", "answer", "context"]):
        if ex["answer"].lower() in ("yes", "no"):
            continue  # a coin flip would score 50%
        paras = [(t, "".join(s)) for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])]
        items.append({"question": ex["question"], "answer": ex["answer"], "paras": paras})
    return items


def make_qa(item, pool, pool_tokens, budget, rng, tok):
    own = list(item["paras"])
    own_tokens = sum(len(tok(f"{t}\n{p}", add_special_tokens=False).input_ids) + 6 for t, p in own)
    titles = {t for t, _ in own}
    docs, total = list(own), own_tokens
    while total < budget:
        j = rng.randrange(len(pool))
        if pool[j][0] in titles:
            continue
        titles.add(pool[j][0])
        docs.append(pool[j])
        total += pool_tokens[j] + 6
    rng.shuffle(docs)
    context = (f"{QA_INSTR}\n\nThe following are given documents.\n\n" +
               "\n\n".join(f"Document {i + 1}:\n{t}\n{p}" for i, (t, p) in enumerate(docs)))
    query = f"\n\n{QA_INSTR}\n\nQuestion: {item['question']}"
    return context, query, "Answer:", [item["answer"]], 32


def ctx_tokens(tok, context):
    return len(tok("<|im_start|>user\n" + context, add_special_tokens=False).input_ids)


def build_ruler(tok, lengths, n, seed, haystack="wikitext", tasks=None, exclude=None):
    """exclude: normalized questions qa_hotpot must not draw (a test set disjoint from an earlier set)."""
    paras = load_wikitext() if haystack == "wikitext" else noise_paragraphs()
    para_tokens = [len(x) for x in tok(paras, add_special_tokens=False).input_ids]
    hotpot = load_hotpot() if haystack == "wikitext" else None
    if hotpot:
        pool = [p for it in hotpot for p in it["paras"]]
        pool_tokens = [len(x) + 2 for x in tok([f"{t}\n{p}" for t, p in pool], add_special_tokens=False).input_ids]
    os.makedirs(DATA, exist_ok=True)
    for length in lengths:
        for task in tasks or TASKS:
            if task == "qa_hotpot" and not hotpot:
                continue
            rng = random.Random(f"{seed}-{task}-{length}")
            pool_q = [it for it in hotpot if normalize(it["question"]) not in exclude] if exclude and hotpot else hotpot
            qa_items = rng.sample(pool_q, n) if task == "qa_hotpot" else None
            if task.startswith("babilong"):
                from qkvsel import babi
                qa_items = rng.sample(babi.load(task.split("_")[1]), n)
            path = os.path.join(DATA, f"ruler_{task}_{length}.jsonl")
            with open(path, "w") as f:
                for i in range(n):
                    budget = int(length * 0.98) - 200  # room for needles, intro and the chat-template prefix
                    for _ in range(5):  # shrink until it fits
                        extra = {}
                        if task.startswith("babilong"):
                            c, q, p, a, m, extra = make_babilong(qa_items[i], paras, para_tokens, budget, random.Random(f"{seed}-{task}-{length}-{i}"))
                        elif task == "qa_hotpot":
                            c, q, p, a, m = make_qa(qa_items[i], pool, pool_tokens, budget, random.Random(f"{seed}-{task}-{length}-{i}"), tok)
                        elif task == "vartrack":
                            c, q, p, a, m = make_vartrack(paras, para_tokens, budget, random.Random(f"{seed}-{task}-{length}-{i}"))
                        else:
                            c, q, p, a, m = make_niah(task, paras, para_tokens, budget, random.Random(f"{seed}-{task}-{length}-{i}"))
                        nt = ctx_tokens(tok, c)
                        if nt <= length:
                            break
                        budget -= nt - length + 256
                    f.write(json.dumps({"id": f"ruler-{task}-{length}-{i}", "bench": "ruler", "task": task,
                                        "target_length": length, "ctx_tokens": nt, "context": c, "query": q,
                                        "answer_prefix": p, "answers": a, "max_new_tokens": m, **extra}) + "\n")
            print(f"wrote {path}")


def build_hotpot_train(tok, lengths, n, seed, pool_items=10000):
    """Selector training data: HotpotQA *train* questions in the qa_hotpot format, haystack paragraphs from other train
    questions (a random pool_items of them), so nothing overlaps the validation-based test files. Writes
    train_qa_hotpot_<length>.jsonl (not matched by the ruler_* globs), ids train-qa_hotpot-<length>-<i>."""
    hotpot = load_hotpot(HOTPOT_TRAIN)
    rng = random.Random(f"{seed}-hotpot-train")
    pool = [p for it in rng.sample(hotpot, min(pool_items, len(hotpot))) for p in it["paras"]]
    pool_tokens = [len(x) + 2 for x in tok([f"{t}\n{p}" for t, p in pool], add_special_tokens=False).input_ids]
    os.makedirs(DATA, exist_ok=True)
    for length in lengths:
        rng = random.Random(f"{seed}-hotpot-train-{length}")
        items = rng.sample(hotpot, n)
        path = os.path.join(DATA, f"train_qa_hotpot_{length}.jsonl")
        with open(path, "w") as f:
            for i, item in enumerate(items):
                budget = int(length * 0.98) - 200
                for _ in range(5):
                    c, q, p, a, m = make_qa(item, pool, pool_tokens, budget, random.Random(f"{seed}-train-{length}-{i}"), tok)
                    nt = ctx_tokens(tok, c)
                    if nt <= length:
                        break
                    budget -= nt - length + 256
                f.write(json.dumps({"id": f"train-qa_hotpot-{length}-{i}", "bench": "ruler", "task": "qa_hotpot",
                                    "split": "train", "target_length": length, "ctx_tokens": nt, "context": c,
                                    "query": q, "answer_prefix": p, "answers": a, "max_new_tokens": m}) + "\n")
        print(f"wrote {path}")


# ------------------------------------------------------------------------------------------------ LongBench v2

def build_longbench(tok, max_len):
    with open(hub_file(LONGBENCH)) as f:
        ds = json.load(f)
    path = os.path.join(DATA, "longbench_v2.jsonl")
    kept = 0
    with open(path, "w") as f:
        for ex in ds:
            if len(ex["context"]) > 8 * max_len:  # certainly longer than max_len tokens; skip tokenizing it
                continue
            context = ("Please read the following text and answer the question below.\n\n<text>\n" +
                       ex["context"] + "\n</text>")
            nt = ctx_tokens(tok, context)
            if nt > max_len:
                continue
            query = (f"\n\nWhat is the correct answer to this question: {ex['question'].strip()}\nChoices:\n"
                     f"(A) {ex['choice_A'].strip()}\n(B) {ex['choice_B'].strip()}\n"
                     f"(C) {ex['choice_C'].strip()}\n(D) {ex['choice_D'].strip()}\n\n"
                     "Format your response as follows: \"The correct answer is (insert answer here)\".")
            f.write(json.dumps({"id": f"lbv2-{ex['_id']}", "bench": "longbench_v2", "task": ex["domain"],
                                "difficulty": ex["difficulty"], "target_length": max_len, "ctx_tokens": nt,
                                "context": context, "query": query, "answer_prefix": "The correct answer is (",
                                "answers": [ex["answer"]], "mcq": True}) + "\n")
            kept += 1
    print(f"wrote {path}: {kept} of {len(ds)} samples fit in {max_len} tokens")


def load_samples(paths):
    out = []
    for p in paths:
        with open(p) as f:
            out += [json.loads(line) for line in f]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--lengths", type=int, nargs="+", default=[32768, 65536, 131072])
    ap.add_argument("--n", type=int, default=50, help="samples per RULER task and length")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--haystack", default="wikitext", choices=["wikitext", "noise"])
    ap.add_argument("--tasks", nargs="+", default=None, help="RULER tasks (default: all)")
    ap.add_argument("--out", default=None, help="output directory (default: data/)")
    ap.add_argument("--skip_longbench", action="store_true")
    ap.add_argument("--download_only", action="store_true", help="fill the HF cache (login node) and exit")
    ap.add_argument("--exclude", nargs="+", default=[],
                    help="jsonl files (globs) whose questions qa_hotpot must not reuse: a fresh test set, e.g. "
                         "--exclude 'data/big/ruler_qa_hotpot_*.jsonl' --seed 1")
    ap.add_argument("--hotpot_train", action="store_true",
                    help="build only the selector training data (train_qa_hotpot_<length>.jsonl from HotpotQA train)")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.download_only:
        from qkvsel import babi
        for spec in (WIKITEXT, HOTPOT, HOTPOT_TRAIN, LONGBENCH) + tuple((r, f.format(split="test")) for r, f in babi.BABI.values()):
            print(hub_file(spec))
        raise SystemExit("datasets cached")
    if args.out:
        DATA = args.out
    if args.hotpot_train:
        build_hotpot_train(tok, args.lengths, args.n, args.seed)
        raise SystemExit
    excl = None
    if args.exclude:
        import glob as _glob
        excl = {normalize(x["query"].split("Question:", 1)[1].strip()) for x in
                load_samples(sorted({p for g in args.exclude for p in _glob.glob(g)})) if "Question:" in x["query"]}
        print(f"excluding {len(excl)} questions")
    build_ruler(tok, args.lengths, args.n, args.seed, args.haystack, args.tasks, excl)
    if not args.skip_longbench:
        build_longbench(tok, max(args.lengths))
