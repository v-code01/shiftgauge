"""Softpick's attention row sum is an exact ratio P / (P + N), zero exactly when no logit
is positive.

Softpick (Zuhri et al. 2025) replaces the softmax attention normalizer with a rectified
one so a row can attend to less than everything, or to nothing:

    softpick(x)_i = ReLU(e^{x_i} - 1) / sum_j |e^{x_j} - 1| .

Split the denominator by the sign of `e^{x_j} - 1`, which is the sign of `x_j`. With

    P = sum_i ReLU(e^{x_i} - 1) = sum_{x_i > 0} (e^{x_i} - 1) ,
    N = sum_i ReLU(1 - e^{x_i}) = sum_{x_i < 0} (1 - e^{x_i}) ,

the numerator mass is exactly `P` and the denominator is `P + N`, so the attention row
sum is exactly

    r(x) = P / (P + N) in [0, 1] ,

with exact boundaries `r = 0` iff `max_i x_i <= 0` (attend to nothing) and `r = 1` iff
`min_i x_i >= 0` (attend to everything). Softmax, by contrast, always sums to exactly 1:
it must allocate a full unit of attention no matter how negative the logits, which is the
forced allocation that produces attention sinks. Softpick's row can instead be empty.
"""
from __future__ import annotations

import torch


def softpick(x):
    """Rectified attention weights ReLU(e^x - 1) / sum |e^x - 1| (may overflow for large x)."""
    t = torch.exp(x) - 1.0
    return torch.relu(t) / t.abs().sum()


def positive_mass(x):
    """P = sum of (e^{x_i} - 1) over positive logits."""
    return torch.relu(torch.exp(x) - 1.0).sum()


def negative_mass(x):
    """N = sum of (1 - e^{x_i}) over negative logits."""
    return torch.relu(1.0 - torch.exp(x)).sum()


def row_sum_law(x):
    """The exact attention row sum r(x) = P / (P + N)."""
    P, N = positive_mass(x), negative_mass(x)
    return P / (P + N)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)

    print("row-sum law r = P / (P + N) matches the direct softpick sum:")
    X = torch.randn(2000, 8)
    err = max((row_sum_law(x) - softpick(x).sum()).abs().item() for x in X)
    print(f"  max |P/(P+N) - sum softpick| = {err:.2e}")
    r = torch.stack([row_sum_law(x) for x in torch.randn(100000, 8)])
    print(f"  row sum over N(0,1) logits: min {r.min():.3f}, mean {r.mean():.3f}, max {r.max():.3f}\n")

    print("exact boundaries: r = 0 iff max logit <= 0, r = 1 iff min logit >= 0:")
    for label, x in [("mixed", torch.tensor([2.0, -1.0, 0.5, -3.0])),
                     ("all <= 0", torch.tensor([-0.5, -1.0, -2.0, -0.1])),
                     ("all >= 0", torch.tensor([1.0, 2.0, 0.5, 3.0]))]:
        print(f"  {label:>9}: softmax sum = {torch.softmax(x, 0).sum().item():.4f}"
              f"   softpick sum = {row_sum_law(x).item():.4f}")
