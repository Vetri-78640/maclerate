import math

from maclerate import Gate, check

BASE = [8.0, 6.0, 4.5, 3.4, 2.6, 2.1, 1.8, 1.6, 1.5, 1.45]


def test_identical_curve_passes():
    ok, reasons = check(BASE, list(BASE))
    assert ok and not reasons


def test_tiny_numerical_noise_passes():
    noisy = [x * (1 + 1e-3 * (-1) ** i) for i, x in enumerate(BASE)]
    assert check(BASE, noisy)[0]


def test_nan_is_rejected_with_the_step():
    bad = list(BASE)
    bad[4] = math.nan
    ok, reasons = check(BASE, bad)
    assert not ok and "step 4" in reasons[0]


def test_inf_is_rejected():
    bad = list(BASE)
    bad[-1] = math.inf
    assert not check(BASE, bad)[0]


def test_silent_stall_is_rejected():
    stalled = [8.0, 7.99, 7.98, 7.98, 7.97, 7.97, 7.96, 7.96, 7.96, 7.95]   # runs fine, learns nothing
    ok, reasons = check(BASE, stalled)
    assert not ok and "stalled" in reasons[0]


def test_wrong_first_loss_is_rejected():
    off = [x * 1.2 for x in BASE]
    ok, reasons = check(BASE, off)
    assert not ok and "first-step loss" in reasons[0]


def test_slower_learning_below_threshold_is_rejected():
    slow = [8.0, 7.2, 6.4, 5.8, 5.3, 4.9, 4.6, 4.4, 4.3, 4.2]
    assert not check(BASE, slow)[0]


def test_candidate_that_learns_more_is_not_penalised():
    better = [x * 0.5 if i else x for i, x in enumerate(BASE)]
    assert check(BASE, better)[0]


def test_length_mismatch_is_rejected():
    assert not check(BASE, BASE[:-1])[0]


def test_baseline_without_progress_skips_the_progress_check_and_warns():
    flat = [1.0] * 10
    gate = Gate()
    ok, _ = check(flat, [1.0] * 10, gate)
    assert ok and gate.warnings


def test_nonfinite_baseline_cannot_be_judged():
    ok, reasons = check([math.nan] * 10, [1.0] * 10)
    assert not ok and "baseline" in reasons[0]


def test_thresholds_are_configurable():
    mild = [8.0, 6.2, 4.8, 3.8, 3.1, 2.6, 2.3, 2.1, 2.0, 1.95]
    assert not check(BASE, mild, Gate(min_progress_ratio=0.95))[0]
    assert check(BASE, mild, Gate(min_progress_ratio=0.8))[0]
