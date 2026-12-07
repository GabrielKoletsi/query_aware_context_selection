"""A small learned token selector: per-token scores from the full run's per-head attention mass.

Input: the attention mass every context token gets from the prompt rows, per query head, in the attention layers the
selector reads ([n_layers * n_heads, ctx_len]), as log(mass * ctx_len / q_len + 1e-3): ~0 for a token that gets its
uniform share, so the scale does not change with the context length or the prompt length. A pointwise projection then
residual blocks of dilated 1-d convolutions along the context (receptive field +-170 tokens with the defaults), so it
can learn which heads matter and how wide a span around a peak to keep. Output: one score per token, used like any
other score by the selection filters (learned_<name> policies in selection.py).
"""
import torch
import torch.nn as nn


class Selector(nn.Module):
    def __init__(self, n_in, width=64, dilations=(1, 4, 16, 64), kernel=5):
        super().__init__()
        self.cfg = dict(n_in=n_in, width=width, dilations=list(dilations), kernel=kernel)
        self.inp = nn.Conv1d(n_in, width, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.GELU(), nn.Conv1d(width, width, kernel, dilation=d, padding=d * (kernel // 2)),
                          nn.GELU(), nn.Conv1d(width, width, 1))
            for d in dilations)
        self.out = nn.Conv1d(width, 1, 1)

    def forward(self, x):
        """x: [B, n_in, T] -> scores [B, T]."""
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)[:, 0]


def features(mass, ctx_len, q_len):
    """mass: [n_layers, n_heads, T] (or a list of [n_heads, T]) -> [n_layers * n_heads, T] float32."""
    if isinstance(mass, (list, tuple)):
        mass = torch.stack([m.float() for m in mass])
    m = mass.float()
    return torch.log(m.clamp_min(0) * (ctx_len / q_len) + 1e-3).reshape(-1, m.shape[-1])


def save(path, net, layers, target, extra=None):
    torch.save({"state": net.state_dict(), "cfg": net.cfg, "layers": list(layers), "target": target,
                **(extra or {})}, path)


def load(path, device="cpu"):
    """(net, layers): the selector and the attention layers whose mass it reads."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = Selector(**ck["cfg"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval(), ck["layers"]


@torch.no_grad()
def score(net, mass, ctx_len, q_len):
    """Per-token scores [ctx_len] from one sample's mass (list of [n_heads, ctx_len] per layer the selector reads)."""
    x = features(mass, ctx_len, q_len)
    p = next(net.parameters())
    return net(x.to(p.device, p.dtype)[None])[0].float()
