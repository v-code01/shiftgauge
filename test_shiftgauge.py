"""Tests for the softpick row-sum law, broken shift-gauge, and stabilization."""
import torch

from gauge import attends_to_nothing, softmax_shift_gap, softpick_row_sum_shifted
from softpick import negative_mass, positive_mass, row_sum_law, softpick
from stabilize import softpick_naive_subtract_max, softpick_stable

torch.set_default_dtype(torch.float64)


def test_row_sum_law_matches_direct():
    torch.manual_seed(0)
    for x in torch.randn(500, 8):
        assert abs(row_sum_law(x).item() - softpick(x).sum().item()) < 1e-12


def test_row_sum_boundaries():
    torch.manual_seed(1)
    X = torch.randn(50000, 8)
    zero = torch.tensor([row_sum_law(x).item() == 0.0 for x in X])
    max_le0 = X.max(1).values <= 0
    one = torch.tensor([abs(row_sum_law(x).item() - 1.0) < 1e-12 for x in X])
    min_ge0 = X.min(1).values >= 0
    assert torch.equal(zero, max_le0)      # r = 0 iff max logit <= 0
    assert torch.equal(one, min_ge0)       # r = 1 iff min logit >= 0


def test_row_sum_is_positive_mass_over_total():
    torch.manual_seed(2)
    x = torch.randn(8)
    P, N = positive_mass(x), negative_mass(x)
    assert abs(row_sum_law(x).item() - (P / (P + N)).item()) < 1e-15


def test_softmax_is_shift_invariant():
    torch.manual_seed(3)
    x = torch.randn(8)
    for c in [-1000.0, -5.0, 5.0, 1000.0]:
        assert softmax_shift_gap(x, c) < 1e-12          # exact gauge
        assert abs(torch.softmax(x + c, 0).sum().item() - 1.0) < 1e-12  # forced sum 1


def test_softpick_breaks_the_gauge_row_sum_sweeps():
    torch.manual_seed(3)
    x = torch.randn(8)
    sums = [softpick_row_sum_shifted(x, c) for c in [-20.0, -2.0, 0.0, 2.0, 20.0]]
    assert sums[0] == 0.0 and abs(sums[-1] - 1.0) < 1e-9   # sweeps 0 -> 1
    assert all(sums[i] <= sums[i + 1] + 1e-12 for i in range(len(sums) - 1))  # monotone


def test_attend_to_nothing_is_unreachable_for_softmax():
    x = torch.tensor([-0.5, -1.0, -2.0, -0.1])
    assert attends_to_nothing(x)                          # softpick row is empty
    assert abs(torch.softmax(x, 0).sum().item() - 1.0) < 1e-12  # softmax still sums to 1


def test_stabilized_equals_direct_but_naive_corrupts():
    x = torch.tensor([2.0, 1.0, 3.0, 0.5])
    assert torch.allclose(softpick_stable(x), softpick(x))          # -e^-m form is exact
    assert not torch.allclose(softpick_stable(x), softpick_naive_subtract_max(x))
    xl = torch.randn(4) + 800.0
    assert torch.isfinite(softpick_stable(xl)).all()               # stable stays finite
    assert softpick_naive_subtract_max(xl).sum().item() == 0.0     # naive collapses


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
