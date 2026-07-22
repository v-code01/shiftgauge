"""Softmax gauges away the absolute logit level; softpick reads it. That broken shift-gauge
is exactly why softpick can refuse to attend.

Softmax is exactly invariant to a constant added to every logit, `softmax(x + c 1) =
softmax(x)`. The absolute logit level is a gauge it discards, so the row always sums to
one and a token is always allocated attention, even a token no key is relevant to. This
forced allocation is the mechanism behind attention sinks.

Softpick breaks the gauge. Because the rectification threshold `e^{x} = 1` sits at the
absolute value `x = 0`, `softpick(x + c 1)` is not equal to `softpick(x)`: as `c` sweeps
from `-inf` to `+inf`, the row sum `r(x + c 1)` sweeps monotonically from `0` to `1`. So
softpick can read the absolute logit level, which is exactly the degree of freedom softmax
throws away, and exactly what lets it output the empty row `r = 0` that softmax can never
reach. This is the attention counterpart of the softmax cross-entropy logit gauge, broken
rather than supplied.
"""
from __future__ import annotations

import torch

from softpick import row_sum_law


def softmax_shift_gap(x, c):
    """max deviation of softmax(x + c) from softmax(x); exactly zero (shift gauge)."""
    return (torch.softmax(x + c, 0) - torch.softmax(x, 0)).abs().max().item()


def softpick_row_sum_shifted(x, c):
    """Softpick row sum after shifting all logits by c; sweeps 0 -> 1, not invariant."""
    return row_sum_law(x + c).item()


def attends_to_nothing(x):
    """True iff softpick attends to nothing, i.e. the row sum is exactly 0."""
    return row_sum_law(x).item() == 0.0


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    x = torch.randn(8)

    print("softmax is shift-invariant (gauges away the absolute level, forced sum = 1):")
    for c in [-1000.0, 0.0, 1000.0]:
        print(f"  c={c:>7}: softmax row sum {torch.softmax(x + c, 0).sum().item():.16f}"
              f"  shift gap {softmax_shift_gap(x, c):.1e}")

    print("\nsoftpick is not shift-invariant: the row sum sweeps 0 -> 1 with c:")
    for c in [-20.0, -2.0, 0.0, 2.0, 20.0]:
        print(f"  c={c:>6}: softpick row sum {softpick_row_sum_shifted(x, c):.4f}")

    print("\nthe empty row r = 0 (attend to nothing) is a state softmax can never reach:")
    x_neg = torch.tensor([-0.5, -1.0, -2.0, -0.1])
    print(f"  all-negative logits: softpick attends to nothing = {attends_to_nothing(x_neg)},"
          f" softmax sum = {torch.softmax(x_neg, 0).sum().item():.1f}")
