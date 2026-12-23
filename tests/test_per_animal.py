"""A group mean and a per-subject readout are different claims."""

from __future__ import annotations

import numpy as np
import pytest

from rejuvenatekit import assess_per_animal_detectability


def _arm(center: float, spread: float, n: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    return list(center + spread * rng.standard_normal(n))


def test_large_effect_supports_a_per_subject_readout() -> None:
    r = assess_per_animal_detectability(
        _arm(0.0, 0.1, 12, 1), _arm(1.0, 0.1, 12, 2), _arm(0.2, 0.1, 12, 3)
    )
    assert r.classifies_age
    assert r.classifies_treatment
    assert r.verdict == "supports per-subject readout"
    assert r.subjects_per_arm_for_power <= 3


def test_a_real_group_effect_can_fail_per_subject() -> None:
    # the measured case: a shift of about a tenth of a gap that is itself only a few SDs wide
    r = assess_per_animal_detectability(
        _arm(0.0, 0.21, 22, 4), _arm(1.0, 0.21, 14, 5), _arm(0.87, 0.21, 13, 6)
    )
    assert r.classifies_age, "the positive control must hold or a null means nothing"
    assert not r.classifies_treatment
    assert r.verdict == "group mean only, not a per-subject readout"
    assert r.subjects_per_arm_for_power > 20


def test_the_young_arm_is_a_positive_control() -> None:
    # a readout that does not track age at all: a null on treatment then says nothing
    r = assess_per_animal_detectability(
        _arm(0.0, 1.0, 10, 7), _arm(0.05, 1.0, 10, 8), _arm(0.04, 1.0, 10, 9)
    )
    assert not r.classifies_age
    assert r.verdict == "readout does not track age in these subjects"


def test_effect_is_reported_as_a_share_of_the_age_gap() -> None:
    r = assess_per_animal_detectability(
        _arm(0.0, 0.05, 10, 10), _arm(1.0, 0.05, 10, 11), _arm(0.5, 0.05, 10, 12)
    )
    assert r.effect_share_of_age_gap == pytest.approx(0.5, abs=0.15)


def test_power_requirement_grows_as_the_effect_shrinks() -> None:
    big = assess_per_animal_detectability(
        _arm(0.0, 0.2, 10, 13), _arm(1.0, 0.2, 10, 14), _arm(0.4, 0.2, 10, 15)
    )
    small = assess_per_animal_detectability(
        _arm(0.0, 0.2, 10, 16), _arm(1.0, 0.2, 10, 17), _arm(0.93, 0.2, 10, 18)
    )
    assert small.subjects_per_arm_for_power > big.subjects_per_arm_for_power


def test_rejects_arms_too_small_to_judge() -> None:
    with pytest.raises(ValueError, match="at least three subjects"):
        assess_per_animal_detectability([0.0, 0.1], [1.0, 1.1, 1.2], [0.8, 0.9, 1.0])


def test_rejects_non_finite_readings() -> None:
    with pytest.raises(ValueError, match="finite"):
        assess_per_animal_detectability([0.0, 0.1, float("nan")], [1.0, 1.1, 1.2], [0.8, 0.9, 1.0])


def test_rejects_controls_with_no_spread() -> None:
    with pytest.raises(ValueError, match="no between-subject spread"):
        assess_per_animal_detectability([0.0] * 4, [1.0] * 4, [0.8, 0.9, 1.0, 0.85])
