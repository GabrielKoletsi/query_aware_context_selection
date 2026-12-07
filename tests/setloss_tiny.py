"""The set-level selector terms (train_encoder --bce_weight / --cover_weight) and the th<p> cutoff they enable.

    python tests/setloss_tiny.py
"""
import math

import numpy as np
import torch

from qkvsel import scorers, selection, train_encoder


def main():
    # 1. cover: a weak evidence sentence costs more than when all evidence is strong; its gradient raises the weakest
    y = np.array([True, True, False, False, False])
    strong = torch.tensor([5.0, 5.0, 0.0, -1.0, -2.0], requires_grad=True)
    weak = torch.tensor([5.0, -1.0, 0.0, -1.0, -2.0], requires_grad=True)
    ls, lw = (train_encoder.set_terms(u, y, cover=1.0) for u in (strong, weak))
    assert lw > ls > 0, (lw, ls)
    lw.backward()
    assert weak.grad[1] < weak.grad[0] <= 0 and weak.grad[2] > 0, weak.grad  # push up evidence 1 most, push down 2
    # 2. bce: balanced, so 1 evidence sentence among many distractors still gets half the weight
    u = torch.zeros(101, requires_grad=True)
    yb = np.zeros(101, bool)
    yb[0] = True
    lb = train_encoder.set_terms(u, yb, bce=1.0)
    assert abs(float(lb) - math.log(2)) < 1e-6
    lb.backward()
    assert abs(float(u.grad[0]) + 0.25) < 1e-6 and abs(float(u.grad[1:].sum()) - 0.25) < 1e-6, u.grad[:3]
    # 3. losses: no evidence -> only the listwise term
    ex = {"t": np.array([1.0, 0.0]), "sp": np.zeros(4, np.float32), "sid": np.array([0, 0, 1, 1])}
    sc = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert torch.allclose(train_encoder.losses(sc, ex, torch.device("cpu"), 0, bce=1, cover=1),
                          train_encoder.losses(sc, ex, torch.device("cpu"), 0))
    # 4. th<p>: absolute mass exp(u) per sentence -> keep sigmoid(u) >= p, best first, the best one always
    lu = np.array([3.0, -0.5, 0.5, -4.0])  # sentence log-odds
    sid = np.repeat(np.arange(4), 3)
    tok = np.log(np.exp(lu) / 3)[sid]  # 3 tokens per sentence, logsumexp = lu
    m = scorers.mass_of(tok, absolute=True)
    assert np.allclose(np.bincount(sid, weights=m), np.exp(lu))
    keep = selection.sent_keep(torch.from_numpy(m)[None].float(), torch.from_numpy(sid), 0, th=0.5)[0].numpy()
    assert keep.tolist() == [True] * 3 + [False] * 3 + [True] * 3 + [False] * 3, keep
    keep = selection.sent_keep(torch.from_numpy(m)[None].float(), torch.from_numpy(sid), 0, th=0.99)[0].numpy()
    assert keep.sum() == 3 and keep[:3].all()  # none passes 0.99 but the best is kept
    keep = selection.sent_keep(torch.from_numpy(m)[None].float(), torch.from_numpy(sid), 3, th=0.3)[0].numpy()
    assert keep.sum() == 3 and keep[:3].all()  # the cap still binds
    assert np.allclose(scorers.mass_of(tok), np.exp(tok - tok.max()))  # relative mass unchanged for the others
    o = selection.parse_policy("score_x:sent:s4:th0.5")
    assert o["th"] == 0.5 and o["cp"] is None
    for bad in ("score_x:th0.5", "score_x:sent:th1", "score_x:sent:cp0.9:th0.5"):
        try:
            selection.parse_policy(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print("setloss_tiny OK")


if __name__ == "__main__":
    main()
