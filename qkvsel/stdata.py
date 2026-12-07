"""State-tracking training (and held-out) data for a token selector: the answer is the latest of several updates, as
in BABILong (never trained on: it stays a held-out task) and in real chat histories, logs and amended documents.
Evidence only (no gold IG): train with train_encoder --ev_mix 1.

    HF_HOME=$PWD/.hf_cache python -m qkvsel.stdata --download_only     # login node
    python -m qkvsel.stdata --out data/sttrain                          # sttrain_<task>_<length>.jsonl + spans.json
    python -m qkvsel.stdata --out data/steval --split validation --sources st_woz=200 st_track=200 --seed 1

Sources:
    st_woz    MultiWOZ 2.1 (ConvLab's copy): a user's chat history with a travel assistant, one session per dialogue.
              The question asks for the final value of one slot of one session ("what type of food did the user finally
              settle on?"); the other sessions never touch that domain, so the session is unambiguous. Evidence = the
              user turn that set the final value (plus the assistant turn before it when the value is only there).
              --changed of the questions are about a slot the user changed: the earlier value is a distractor.
    st_track  synthetic courier logs in WikiText (in order, like BABILong, other wording and entities): couriers drive
              between depots, collect and drop parcels, parcels get rerouted. Where is a courier (evidence: its last
              move) or a parcel (carried: the last collection + the courier's last move; else the drop or reroute that
              put it there, with the courier's move before a drop).
--split train (default) uses MultiWOZ train; validation uses its validation dialogues (st_track: pass another --seed).
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import zipfile

from qkvsel import data
from qkvsel.igdata import LENGTHS, WEIGHTS, allocate

WOZ = ("ConvLab/multiwoz21", "data.zip")
SOURCES = {"st_woz": 6000, "st_track": 6000}
WOZ_INTRO = ("Below is a user's chat history with a travel assistant, over several sessions. Answer the question "
             "about it. Only give me the answer and do not output any other words.\n\n")
SLOT_Q = {  # (domain, slot) -> the question's wording
    ("restaurant", "food"): "what type of food did the user finally settle on for the restaurant",
    ("restaurant", "price range"): "what price range did the user finally want for the restaurant",
    ("restaurant", "area"): "in which area did the user finally want the restaurant",
    ("restaurant", "name"): "which restaurant did the user finally choose",
    ("restaurant", "book time"): "for what time did the user finally book the restaurant",
    ("restaurant", "book day"): "for which day did the user finally book the restaurant",
    ("restaurant", "book people"): "for how many people did the user finally book the restaurant",
    ("hotel", "name"): "which hotel did the user finally choose",
    ("hotel", "area"): "in which area did the user finally want the hotel",
    ("hotel", "price range"): "what price range did the user finally want for the hotel",
    ("hotel", "stars"): "how many stars did the user finally want for the hotel",
    ("hotel", "type"): "what type of accommodation did the user finally want",
    ("hotel", "book stay"): "for how many nights did the user finally book the hotel",
    ("hotel", "book day"): "on which day did the user's hotel stay finally start",
    ("hotel", "book people"): "for how many people did the user finally book the hotel",
    ("attraction", "type"): "what type of attraction did the user finally ask for",
    ("attraction", "area"): "in which area did the user finally want the attraction",
    ("attraction", "name"): "which attraction did the user finally ask about",
    ("train", "destination"): "where was the user's train finally going to",
    ("train", "departure"): "where did the user's train finally leave from",
    ("train", "day"): "on which day did the user finally want to travel by train",
    ("train", "leave at"): "after what time did the user finally want the train to leave",
    ("train", "arrive by"): "by what time did the user finally want the train to arrive",
    ("train", "book people"): "for how many people did the user finally book the train",
    ("taxi", "destination"): "where was the user's taxi finally going to",
    ("taxi", "departure"): "where was the user's taxi finally picking them up",
    ("taxi", "leave at"): "after what time did the user finally want the taxi to leave",
    ("taxi", "arrive by"): "by what time did the user finally want the taxi to arrive",
}


# --------------------------------------------------------------------------------------------------- MultiWOZ


def load_woz(split):
    """Dialogues of one split: [(domains, [(speaker, utterance)], questions)], questions [(domain, slot, value,
    evidence turn indices, changed)]."""
    with zipfile.ZipFile(data.hub_file(WOZ)) as z:
        dials = json.loads(z.read("data/dialogues.json"))
    out = []
    for d in dials:
        if d["data_split"] != split:
            continue
        turns = [(t["speaker"], " ".join(t["utterance"].split())) for t in d["turns"]]
        hist, prev = {}, {}
        for i, t in enumerate(d["turns"]):
            if t["speaker"] != "user":
                continue
            for dom, slots in t["state"].items():
                for s, v in slots.items():
                    if v and prev.get((dom, s)) != v:
                        hist.setdefault((dom, s), []).append((i, v))
                        prev[dom, s] = v
        qs = []
        for (dom, s), h in hist.items():
            i, v = h[-1]
            v = v.split("|")[0].strip()
            if (dom, s) not in SLOT_Q or not v or v.lower() in ("dontcare", "none", "not mentioned"):
                continue
            ev = [i] if v.lower() in turns[i][1].lower() else []
            if not ev and i and v.lower() in turns[i - 1][1].lower():
                ev = [i - 1, i]
            if not ev:
                continue  # the value is in neither turn (annotation from context): no evidence to point at
            old = [x for _, x in h[:-1] if x.split("|")[0].strip().lower() != v.lower()]
            changed = bool(old) and any(o.split("|")[0].strip().lower() in " ".join(u for _, u in turns[:i]).lower()
                                        for o in old)  # the earlier value was said, so it is a real distractor
            qs.append((dom, s, v, ev, changed))
        doms = {dom for dom in d["domains"] if dom != "general"}
        out.append((doms, turns, qs))
    return out


def session_text(turns):
    return [f"{'User' if sp == 'user' else 'Assistant'}: {u}" for sp, u in turns]


def make_woz(dial, q, pool, pool_tokens, budget, rng):
    doms, turns, _ = dial
    dom, slot, value, ev_turns, _ = q
    sessions, total = [None], sum(len(u) for _, u in turns) // 3 + 10 * len(turns)
    used, tries = set(), 0
    while total < budget and tries < 50 * len(pool):
        tries += 1
        j = rng.randrange(len(pool))
        if dom in pool[j][0] or j in used:
            continue  # another session about the same domain would make the question ambiguous
        used.add(j)
        sessions.append(j)
        total += pool_tokens[j]
    rng.shuffle(sessions)
    context, evidence = WOZ_INTRO, []
    for k, j in enumerate(sessions):
        context += f"Session {k + 1}:\n"
        lines = session_text(turns if j is None else pool[j][1])
        for i, line in enumerate(lines):
            if j is None and i in ev_turns:
                evidence.append([len(context), len(context) + len(line)])
            context += line + "\n"
        context += "\n"
    query = f"\n\nQuestion: In the session about a {dom}, {SLOT_Q[dom, slot]}?"
    return context.rstrip() + "\n", query, "Answer:", [value], 16, evidence


# --------------------------------------------------------------------------------------------------- couriers

COURIERS = ["Okafor", "Lindqvist", "Moreau", "Tanaka", "Haddad", "Kowalski", "Ferreira", "Nakamura", "Osei", "Brennan",
            "Ivanova", "Delacroix", "Mbeki", "Sorensen", "Castillo", "Rahman"]
DEPOTS = ["Ashford", "Bramley", "Caldwell", "Dunmore", "Eastleigh", "Fenwick", "Glenrock", "Harlow", "Kingsbridge",
          "Marston", "Northfield", "Redhill"]
MOVE = ["Courier {c} drove to the {p} depot.", "Courier {c} arrived at the {p} depot.",
        "Courier {c} headed over to the {p} depot.", "The van of courier {c} pulled into the {p} depot."]
TAKE = ["Courier {c} collected parcel {x}.", "Courier {c} loaded parcel {x} into the van.",
        "Parcel {x} was handed to courier {c}."]
DROP = ["Courier {c} dropped off parcel {x}.", "Courier {c} unloaded parcel {x}.",
        "Courier {c} left parcel {x} at the counter."]
ROUTE = ["Parcel {x} was rerouted to the {p} depot.", "Parcel {x} was transferred to the {p} depot by rail.",
         "Dispatch sent parcel {x} to the {p} depot."]
PLACE = ["Parcel {x} is waiting at the {p} depot.", "Parcel {x} was registered at the {p} depot."]
TRACK_INTRO = ("Below is a delivery log hidden in some random text. Answer the question based only on the log. "
               "Answer with one word: the depot.\n\n<context>\n")


def courier_story(rng):
    """(events [(text, kind)], question, answer, evidence event indices): a logistics world played forward."""
    cs = rng.sample(COURIERS, rng.randint(2, 4))
    xs = [f"{rng.choice('ABCDEFGHKMNPRSTW')}-{rng.randint(100, 999)}" for _ in range(rng.randint(2, 4))]
    xs = list(dict.fromkeys(xs))
    ps = rng.sample(DEPOTS, rng.randint(4, 7))
    ev, at, last_move = [], {}, {}
    where, carrier, why = {}, {}, {}  # parcel -> depot, parcel -> courier (while carried), parcel -> deciding events
    for c in cs:
        at[c] = rng.choice(ps)
        last_move[c] = len(ev)
        ev.append(rng.choice(MOVE).format(c=c, p=at[c]))
    for x in xs:
        where[x] = rng.choice(ps)
        why[x] = [len(ev)]
        ev.append(rng.choice(PLACE).format(x=x, p=where[x]))
    rng.shuffle(order := list(range(len(ev))))
    ev = [ev[i] for i in order]  # the opening facts in random order; their indices follow
    pos = {i: k for k, i in enumerate(order)}
    last_move = {c: pos[i] for c, i in last_move.items()}
    why = {x: [pos[i] for i in w] for x, w in why.items()}
    for _ in range(rng.randint(8, 40)):
        r = rng.random()
        c = rng.choice(cs)
        if r < 0.45:
            at[c] = rng.choice([p for p in ps if p != at[c]])
            last_move[c] = len(ev)
            ev.append(rng.choice(MOVE).format(c=c, p=at[c]))
        elif r < 0.65:
            here = [x for x in xs if x not in carrier and where[x] == at[c]]
            if not here:
                continue
            x = rng.choice(here)
            carrier[x], why[x] = c, [len(ev)]
            ev.append(rng.choice(TAKE).format(c=c, x=x))
        elif r < 0.85:
            mine = [x for x in xs if carrier.get(x) == c]
            if not mine:
                continue
            x = rng.choice(mine)
            del carrier[x]
            where[x], why[x] = at[c], [last_move[c], len(ev)]
            ev.append(rng.choice(DROP).format(c=c, x=x))
        else:
            free = [x for x in xs if x not in carrier]
            if not free:
                continue
            x = rng.choice(free)
            where[x], why[x] = rng.choice([p for p in ps if p != where[x]]), [len(ev)]
            ev.append(rng.choice(ROUTE).format(x=x, p=where[x]))
    if rng.random() < 0.4:
        c = rng.choice(cs)
        return ev, f"Where is courier {c} now?", at[c], [last_move[c]]
    x = rng.choice(xs)
    if x in carrier:
        c = carrier[x]
        return ev, f"Where is parcel {x} now?", at[c], sorted({why[x][0], last_move[c]})
    return ev, f"Where is parcel {x} now?", where[x], sorted(set(why[x]))


def make_track(paras, para_tokens, budget, rng):
    ev, question, answer, support = courier_story(rng)
    hay = data.insert(data.fill(paras, para_tokens, budget, rng), [(i,) for i in range(len(ev))], rng, ordered=True)
    context, evidence = TRACK_INTRO, []
    for k, x in enumerate(hay):
        if k:
            context += "\n\n"
        if isinstance(x, tuple):
            if x[0] in support:
                evidence.append([len(context), len(context) + len(ev[x[0]])])
            x = ev[x[0]]
        context += x
    context += "\n</context>"
    return context, f"\n\nQuestion: {question}", "Answer:", [answer], 16, evidence


# --------------------------------------------------------------------------------------------------- build

_G = {}  # shared with forked workers


def write_file(job):
    task, length, n, seed, out, prefix, start = job
    tok = _G["tok"]
    path = os.path.join(out, f"{prefix}_{task}_{length}.jsonl")
    qs = _G["woz_q"][start: start + n] if task == "st_woz" else None  # disjoint questions per length file
    spans = {}
    with open(path, "w") as f:
        for i in range(n):
            budget = int(length * 0.98) - 200
            for _ in range(5):
                r = random.Random(f"{seed}-{task}-{length}-{i}")
                if task == "st_woz":
                    d, q = qs[i]
                    c, qu, p, a, m, ev = make_woz(_G["woz"][d], q, _G["woz"], _G["woz_tokens"], budget, r)
                else:
                    c, qu, p, a, m, ev = make_track(_G["paras"], _G["para_tokens"], budget, r)
                nt = data.ctx_tokens(tok, c)
                if nt <= length:
                    break
                budget -= nt - length + 256
            sid = f"{prefix}-{task}-{length}-{i}"
            spans[sid] = {"gold_sp": ev}
            f.write(json.dumps({"id": sid, "bench": prefix, "task": task, "split": prefix, "target_length": length,
                                "ctx_tokens": nt, "context": c, "query": qu, "answer_prefix": p, "answers": a,
                                "max_new_tokens": m, "evidence": ev}) + "\n")
    return path, spans


def woz_questions(dials, n, changed, rng):
    """n (dialogue index, question): a share `changed` about slots the user changed (all of them if fewer)."""
    ch = [(i, q) for i, d in enumerate(dials) for q in d[2] if q[4]]
    un = [(i, q) for i, d in enumerate(dials) for q in d[2] if not q[4]]
    k = min(len(ch), max(int(n * changed), n - len(un)))  # too few unchanged ones: more changed ones
    qs = rng.sample(ch, k) + rng.sample(un, min(len(un), n - k))
    rng.shuffle(qs)
    return qs


def build(tok, out, sources, lengths, weights, seed=0, workers=1, split="train", changed=0.5, wikitext=None,
          woz=None):
    os.makedirs(out, exist_ok=True)
    prefix = "sttrain" if split == "train" else "steval"
    _G.update(tok=tok)
    if "st_woz" in sources:
        dials = woz if woz is not None else load_woz(split)
        _G["woz"] = dials
        _G["woz_tokens"] = [len(x) + 2 * len(d[1]) + 4 for d, x in
                            zip(dials, tok(["\n".join(session_text(d[1])) for d in dials],
                                           add_special_tokens=False).input_ids)]
        qs = woz_questions(dials, sources["st_woz"], changed, random.Random(f"{seed}-woz"))
        sources = {**sources, "st_woz": len(qs)}
        _G["woz_q"] = qs
        print(f"st_woz ({split}): {len(dials)} dialogues, {sum(len(d[2]) for d in dials)} questions with evidence, "
              f"{sum(q[4] for d in dials for q in d[2])} about a changed slot; using {len(qs)} "
              f"({sum(q[4] for _, q in qs)} changed)", flush=True)
    if "st_track" in sources:
        paras = wikitext if wikitext is not None else data.load_wikitext()
        _G["paras"], _G["para_tokens"] = paras, [len(x) for x in tok(paras, add_special_tokens=False).input_ids]
    jobs = []
    for task, n in sources.items():
        start = 0
        for length, c in zip(lengths, allocate(n, weights)):
            if c > 0:
                jobs.append((task, length, c, seed, out, prefix, start))
                start += c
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
    ap.add_argument("--out", default="data/sttrain")
    ap.add_argument("--sources", nargs="+", default=[f"{k}={v}" for k, v in SOURCES.items()],
                    help="task=n_samples (spread over the lengths by --weights)")
    ap.add_argument("--split", default="train", choices=["train", "validation", "test"], help="MultiWOZ split")
    ap.add_argument("--changed", type=float, default=0.5, help="st_woz: share of questions about a changed slot")
    ap.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    ap.add_argument("--weights", type=float, nargs="+", default=WEIGHTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--download_only", action="store_true")
    args = ap.parse_args()
    if args.download_only:
        for spec in (WOZ, data.WIKITEXT):
            print(data.hub_file(spec))
        raise SystemExit("cached")
    assert len(args.lengths) == len(args.weights)
    from transformers import AutoTokenizer
    from qkvsel import model as qmodel
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    sources = {k: int(v) for k, v in (s.split("=") for s in args.sources)}
    w = [x / sum(args.weights) for x in args.weights]
    build(tok, args.out, sources, args.lengths, w, args.seed, args.workers, args.split, args.changed)


if __name__ == "__main__":
    main()
