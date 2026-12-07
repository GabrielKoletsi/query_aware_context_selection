"""bAbI stories (Weston et al. 2015) with their supporting facts, for the BABILong-style tasks in qkvsel.data.

The bAbI test stories (qa1-qa3) are replayed sentence by sentence to recover which facts answer the question; the
released copies on the HF hub keep the stories and answers but not the supporting-fact ids. The replay must reproduce
bAbI's own answer, which `check` asserts for every story.
    qa1  Where is <person>?                 1 fact:  the person's last move
    qa2  Where is the <object>?             2 facts: who took (or dropped) it, and where that person was or went
    qa3  Where was the <object> before the <place>?   3 facts: the take, the move into <place>, and the move that
                                            brought the object to the place before it
"""
import re

BABI = {f"qa{i}": ("RawthiL/babi_tasks", f"data/task_{i}-{name}/babi-{{split}}.parquet")
        for i, name in ((1, "single_supporting_fact"), (2, "two_supporting_facts"), (3, "three_supporting_facts"))}

MOVE = re.compile(r"^(\w+) (?:moved|went|went back|journeyed|travelled) to the (\w+)\.$")
TAKE = re.compile(r"^(\w+) (?:got|grabbed|took|picked up) the (\w+)(?: there)?\.$")
DROP = re.compile(r"^(\w+) (?:dropped|discarded|left|put down) the (\w+)(?: there)?\.$")


def replay(sents, question):
    """(answer, sorted indices of the supporting sentences) for a qa1-qa3 question about the story `sents`."""
    where, move_of = {}, {}      # person -> place, index of the move that put them there
    holder, took = {}, {}        # object -> person holding it (None: on the floor), index of the take / drop
    obj_place = {}               # object -> place, and the facts that put it there
    hist = {}                    # object -> [(place, facts that brought it there)]
    for i, s in enumerate(sents):
        if m := MOVE.match(s):
            p, place = m.groups()
            where[p], move_of[p] = place, i
            for o, h in holder.items():
                if h == p:
                    obj_place[o] = (place, (took[o], i))
                    hist[o].append((place, (took[o], i)))
        elif m := TAKE.match(s):
            p, o = m.groups()
            holder[o], took[o] = p, i
            if o not in hist or obj_place[o][0] != where.get(p):
                obj_place[o] = (where.get(p), (i, move_of.get(p)))
                hist.setdefault(o, []).append(obj_place[o])
        elif m := DROP.match(s):
            p, o = m.groups()
            holder[o], took[o] = None, i
            obj_place[o] = (where.get(p), (i, move_of.get(p)))
        else:
            raise ValueError(f"unknown sentence {s!r}")
    if m := re.match(r"^Where is (\w+)\?$", question):
        p = m.group(1)
        return where[p], [move_of[p]]
    if m := re.match(r"^Where is the (\w+)\?$", question):
        place, facts = obj_place[m.group(1)]
        return place, sorted({f for f in facts if f is not None})
    if m := re.match(r"^Where was the (\w+) before the (\w+)\?$", question):
        o, target = m.groups()
        h = hist[o]
        j = max(k for k in range(1, len(h)) if h[k][0] == target and h[k - 1][0] != target)
        return h[j - 1][0], sorted({f for f in h[j][1] + h[j - 1][1] if f is not None})
    raise ValueError(f"unknown question {question!r}")


def load(task, split="test"):
    """[{"sents": [...], "question", "answer", "support": [indices]}] for qa1-qa3, replay checked against bAbI."""
    from qkvsel import data
    spec = BABI[task]
    out = []
    for ex in data.read_parquet((spec[0], spec[1].format(split=split))):
        sents = ex["passage"].strip().split("\n")
        ans, sup = replay(sents, ex["question"].strip())
        if ans != ex["answer"].strip():
            raise AssertionError(f"{task}: replay gives {ans!r}, bAbI {ex['answer']!r} for {ex['question']!r}")
        out.append({"sents": sents, "question": ex["question"].strip(), "answer": ans, "support": sup})
    return out
