"""Because softpick is not shift-invariant, softmax's subtract-the-max stabilization is
invalid, and the paper's unusual `-e^{-m}` term is the unique correction that restores it.

Large logits make `e^{x}` overflow, so the numerator and denominator need stabilizing. For
softmax the fix is free: `softmax(x) = softmax(x - m)`, subtracting the max `m` changes
nothing. For softpick it is not, because softpick is not shift-invariant. The exact reason
is a multiplicative identity:

    e^{x_i} - 1 = e^{m} ( e^{x_i - m} - e^{-m} ) .

The `e^{m}` factor is common to every term, so it cancels in the numerator-over-denominator
ratio, leaving softpick invariant to that rescale. But the cancellation only works if the
subtracted-off form keeps the reference as `-e^{-m}`, not `-1`. Replacing the `-1` with a
`-1` after subtracting the max, the naive softmax-style stabilization, is not stabilization
but corruption: it computes a different function. That is why the deployed stabilized
softpick carries the otherwise-mysterious `-e^{-m}` term.
"""
from __future__ import annotations

import torch


def softpick_stable(x):
    """Overflow-safe softpick: subtract the max m and carry the -e^{-m} reference."""
    m = x.max()
    t = torch.exp(x - m) - torch.exp(-m)
    return torch.relu(t) / t.abs().sum()


def softpick_naive_subtract_max(x):
    """The WRONG stabilization: subtract the max but keep the -1 reference (softmax style)."""
    m = x.max()
    t = torch.exp(x - m) - 1.0
    return torch.relu(t) / t.abs().sum()


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)

    print("the stabilized form equals the direct softpick exactly (mid-range logits):")
    from softpick import softpick
    x = torch.tensor([2.0, 1.0, 3.0, 0.5])
    print(f"  max |softpick_stable - softpick| = "
          f"{(softpick_stable(x) - softpick(x)).abs().max().item():.2e}\n")

    print("on large logits (+800) the -e^{-m} form stays correct, naive subtract-max collapses:")
    xl = torch.randn(4) + 800.0
    print(f"  stable (-e^-m):        {[round(v.item(), 3) for v in softpick_stable(xl)]}"
          f"  sum {softpick_stable(xl).sum().item():.3f}")
    print(f"  naive subtract-max -1: {[round(v.item(), 3) for v in softpick_naive_subtract_max(xl)]}"
          f"  sum {softpick_naive_subtract_max(xl).sum().item():.3f}  (corrupted)")

    print("\nthe two differ on ordinary logits too (naive is a different function):")
    diff = (softpick_stable(x) - softpick_naive_subtract_max(x)).abs().max().item()
    print(f"  max |stable - naive| on mid-range logits = {diff:.4f}")
