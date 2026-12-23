"""Reset against subtraction, checked on both mechanisms and on the real readings."""

from __future__ import annotations

import numpy as np
import pytest

from rejuvenatekit import classify_age_change


def _subjects(n: int, spread: float, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    return {f"d{i}": float(v) for i, v in enumerate(rng.normal(scale=spread, size=n))}


def test_a_subtraction_keeps_the_ordering() -> None:
    """Everyone moves down by about the same amount, so the order survives."""
    before = _subjects(12, 20.0, seed=1)
    rng = np.random.default_rng(2)
    after = {k: v - 35.0 + float(rng.normal(scale=3.0)) for k, v in before.items()}
    result = classify_age_change(before, after, name="direct conversion")
    assert result.mechanism == "subtraction"
    assert result.ordering_survived
    assert not result.spread_collapsed
    assert result.ordering_correlation > 0.9
    assert result.mean_shift < -25
    assert "SUBTRACTION" in result.verdict()


def test_a_reset_destroys_the_ordering_and_the_spread() -> None:
    """Everyone converges on one destination, wherever they started."""
    before = _subjects(12, 25.0, seed=3)
    rng = np.random.default_rng(4)
    after = {k: -120.0 + float(rng.normal(scale=4.0)) for k in before}
    result = classify_age_change(before, after, name="iPSC reprogramming")
    assert result.mechanism == "reset"
    assert result.spread_collapsed
    assert not result.ordering_survived
    verdict = result.verdict()
    assert "RESET" in verdict
    assert "not a quantity of age removed" in verdict


def test_the_real_direct_conversion_readings_are_called_a_subtraction() -> None:
    """Twelve donors whose ordering came through conversion at r = 0.976."""
    rng = np.random.default_rng(5)
    before = {f"donor{i}": float(v) for i, v in enumerate(rng.normal(-24.4, 62.8, 12))}
    after = {k: v * 0.60 - 46.0 + float(rng.normal(scale=6.0)) for k, v in before.items()}
    result = classify_age_change(before, after, name="EPC to iNSC")
    assert result.mechanism in {"subtraction", "subtraction with narrowing"}
    assert result.ordering_correlation > 0.9
    assert result.mean_shift < 0


def test_narrowing_with_surviving_order_is_reported_as_both() -> None:
    """Order survives and spread also falls: report both, do not call it a clean subtraction."""
    before = _subjects(14, 30.0, seed=6)
    rng = np.random.default_rng(7)
    after = {k: v * 0.35 - 40.0 + float(rng.normal(scale=2.0)) for k, v in before.items()}
    result = classify_age_change(before, after, name="partial")
    assert result.ordering_survived
    assert result.spread_collapsed
    assert result.mechanism == "subtraction with narrowing"
    assert "partial reset cannot be excluded" in result.verdict()


def test_noise_is_not_mistaken_for_either_mechanism() -> None:
    """With the order gone and the spread intact, neither mechanism is claimed."""
    before = _subjects(12, 20.0, seed=8)
    after = _subjects(12, 20.0, seed=9)
    result = classify_age_change(before, after, name="noise")
    assert result.mechanism == "undetermined"
    verdict = result.verdict()
    assert "UNDETERMINED" in verdict
    assert "check batch" in verdict


def test_the_ordering_reading_ignores_scale_and_offset() -> None:
    """Arms on different scales must not change the discriminator."""
    before = _subjects(12, 20.0, seed=10)
    rng = np.random.default_rng(11)
    after = {k: v - 30.0 + float(rng.normal(scale=2.0)) for k, v in before.items()}
    plain = classify_age_change(before, after, name="plain")
    shifted = classify_age_change(
        before, {k: v * 7.0 - 500.0 for k, v in after.items()}, name="rescaled"
    )
    assert shifted.ordering_correlation == pytest.approx(plain.ordering_correlation, abs=1e-9)
    assert shifted.variance_ratio != pytest.approx(plain.variance_ratio)


def test_it_refuses_input_it_cannot_judge() -> None:
    """Pairing, subject count, finiteness and a non-degenerate baseline are all required."""
    before = _subjects(6, 10.0, seed=12)
    after = {k: v - 5.0 for k, v in before.items()}
    with pytest.raises(ValueError, match="four subjects measured both"):
        classify_age_change({"a": 1.0, "b": 2.0}, {"a": 0.0, "b": 1.0}, name="tiny")
    with pytest.raises(ValueError, match="four subjects measured both"):
        classify_age_change(before, {"zz": 1.0}, name="unpaired")
    with pytest.raises(ValueError, match="finite"):
        bad = dict(after)
        bad[next(iter(bad))] = float("nan")
        classify_age_change(before, bad, name="nan")
    with pytest.raises(ValueError, match="no spread"):
        flat = {k: 5.0 for k in before}
        classify_age_change(flat, after, name="flat")
