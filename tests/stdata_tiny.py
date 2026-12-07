"""The state-tracking data builder (qkvsel.stdata) without downloads: courier logs replayed from their text (the answer
and its evidence must follow from the log alone), MultiWOZ sessions from fake dialogues, and build() end to end.

    python tests/stdata_tiny.py
"""
import glob
import json
import os
import random
import re
import sys
import tempfile

from qkvsel import data, stdata


def replay(events):
    """Courier and parcel positions from the log text alone, and the index of each one's last deciding event."""
    at, where, carrier, last = {}, {}, {}, {}
    pats = [(t, re.compile(re.escape(t).replace(r"\{c\}", r"(?P<c>\w+)").replace(r"\{p\}", r"(?P<p>\w+)")
                           .replace(r"\{x\}", r"(?P<x>[A-Z]-\d+)") + "$"))
            for kind in (stdata.MOVE, stdata.TAKE, stdata.DROP, stdata.ROUTE, stdata.PLACE) for t in kind]
    for i, e in enumerate(events):
        m = next((m for t, p in pats if (m := p.match(e))), None)
        assert m, e
        g = m.groupdict()
        if "c" in g and "p" in g:
            at[g["c"]], last[g["c"]] = g["p"], i
        elif "c" in g and any(e == t.format(c=g["c"], x=g["x"]) for t in stdata.TAKE):
            assert where[g["x"]] == at[g["c"]] and g["x"] not in carrier, e  # taken where it is
            carrier[g["x"]] = g["c"]
        elif "c" in g:
            assert carrier.pop(g["x"]) == g["c"], e
            where[g["x"]] = at[g["c"]]
        else:
            assert g["x"] not in carrier, e
            where[g["x"]] = g["p"]
    return at, where, carrier


def main():
    # 1. courier logs: the answer follows from the text, and the evidence events name the entity (or its courier)
    for seed in range(400):
        rng = random.Random(seed)
        ev, q, a, sup = stdata.courier_story(rng)
        at, where, carrier = replay(ev)
        m = re.match(r"Where is (courier|parcel) (\S+) now\?$", q)
        kind, name = m.group(1), m.group(2)
        want = at[name] if kind == "courier" else at[carrier[name]] if name in carrier else where[name]
        assert a == want, (seed, q, a, want)
        assert sup and all(0 <= i < len(ev) for i in sup), (seed, sup)
        assert any(name in ev[i] for i in sup), (seed, q, [ev[i] for i in sup])
        if kind == "parcel" and name in carrier:  # the collection, and the courier's last move
            assert any(carrier[name] in ev[i] and a in ev[i] for i in sup), (seed, [ev[i] for i in sup])
        assert any(a in ev[i] for i in sup), (seed, q, a, [ev[i] for i in sup])

    # 2. MultiWOZ sessions: the asked session's evidence lines, other sessions never about that domain
    turns = [("user", "I need a cheap restaurant serving thai food."), ("system", "Sure, any area?"),
             ("user", "Actually make it indian food instead."), ("system", "Booked.")]
    other = [("user", "I need a train to ely."), ("system", "Leaving when?")]
    dials = [({"restaurant"}, turns, [("restaurant", "food", "indian", [2], True)])]
    dials += [({"train"}, other, []) for _ in range(30)] + [({"restaurant"}, turns, []) for _ in range(5)]
    paras = [f"Paragraph {i} of filler text about nothing in particular. " * 6 for i in range(400)]
    c, q, p, a, m, ev = stdata.make_woz(dials[0], dials[0][2][0], dials, [40] * len(dials), 300, random.Random(0))
    assert a == ["indian"] and "restaurant" in q and "food" in q, q
    assert [c[b:e] for b, e in ev] == ["User: Actually make it indian food instead."], ev
    assert c.count("thai") == 1 and c.count("Session ") >= 3, c  # only the asked session is about a restaurant

    # 3. build(): files, spans, lengths (a whitespace tokenizer)
    class Tok:
        def __call__(self, x, add_special_tokens=False):
            r = type("R", (), {})()
            r.input_ids = [s.split() for s in x] if isinstance(x, list) else x.split()
            return r

    tmp = tempfile.mkdtemp()
    stdata.build(Tok(), tmp, {"st_woz": 1, "st_track": 6}, [512, 1024], [0.5, 0.5], workers=1, wikitext=paras,
                 woz=dials)
    samples = data.load_samples(glob.glob(os.path.join(tmp, "sttrain_*.jsonl")))
    spans = json.load(open(os.path.join(tmp, "spans.json")))
    assert len(samples) == 7 and set(spans) == {s["id"] for s in samples}, len(samples)
    for s in samples:
        assert s["ctx_tokens"] <= s["target_length"] and s["evidence"], s["id"]
        assert spans[s["id"]]["gold_sp"] == s["evidence"]
        for b, e in s["evidence"]:
            t = s["context"][b:e]
            assert t.startswith(("User:", "Assistant:", "Courier", "Parcel", "The van", "Dispatch")), t
    print("stdata_tiny OK")


if __name__ == "__main__":
    sys.exit(main())
