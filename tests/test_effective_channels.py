"""Effective channel counting, checked against the arrays it was measured on."""

from __future__ import annotations

import numpy as np
import pytest

from rejuvenatekit import effective_channel_count


def _correlated(channels: int, observations: int, independent: int, seed: int) -> list[list[float]]:
    """Build channels spanned by a known number of independent sources."""
    rng = np.random.default_rng(seed)
    sources = rng.normal(size=(independent, observations))
    mixing = rng.normal(size=(channels, independent))
    return (mixing @ sources).tolist()


def test_it_recovers_a_known_number_of_sources() -> None:
    """Thirty channels driven by four sources do not count as thirty."""
    result = effective_channel_count(_correlated(30, 200, 4, seed=0), name="four sources")
    assert result.nominal == 30
    assert 2.0 < result.participation_ratio < 6.0
    assert result.redundancy > 5.0
    assert result.treats_channels_as_independent_by > 5.0


def test_independent_channels_count_as_themselves() -> None:
    """White channels carry their nominal count, and invert safely."""
    rng = np.random.default_rng(1)
    result = effective_channel_count(rng.normal(size=(6, 400)).tolist(), name="white")
    assert result.participation_ratio > 5.0
    assert result.condition_number < 3.0
    assert result.inversion_is_safe
    assert result.shrinkage_for_safety == 0.0
    assert "inverse-covariance weighting is reasonable" in result.verdict()


def test_an_ill_conditioned_covariance_refuses_inversion() -> None:
    """A near-null direction puts most of the inverse where the data says least."""
    result = effective_channel_count(_correlated(6, 11, 2, seed=3), name="six tissues")
    assert not result.inversion_is_safe
    assert result.worst_direction_share >= 0.5
    assert result.condition_number > 10.0
    verdict = result.verdict()
    assert "DO NOT INVERT THIS COVARIANCE" in verdict
    assert "estimate worst" in verdict
    fix = result.shrinkage_for_safety
    assert fix is None or 0.0 < fix < 1.0


def test_shrinkage_when_offered_actually_fixes_the_conditioning() -> None:
    """The reported shrinkage is verified, not asserted."""
    result = effective_channel_count(_correlated(6, 40, 3, seed=5), name="shrinkable")
    fix = result.shrinkage_for_safety
    if fix:
        arr = np.asarray(_correlated(6, 40, 3, seed=5), dtype=float)
        centred = arr - arr.mean(axis=1, keepdims=True)
        cov = centred @ centred.T / arr.shape[1]
        mean_eigen = float(np.trace(cov) / 6)
        lam = np.linalg.eigvalsh((1 - fix) * cov + fix * mean_eigen * np.eye(6))
        inverse = 1.0 / lam[lam > 0]
        assert float(inverse.max() / inverse.sum()) < 0.5


def test_it_refuses_input_it_cannot_judge() -> None:
    """Shape, size and finiteness are all checked."""
    with pytest.raises(ValueError, match="two-dimensional"):
        effective_channel_count([1.0, 2.0, 3.0], name="flat")  # type: ignore[list-item]
    with pytest.raises(ValueError, match="two channels"):
        effective_channel_count([[1.0, 2.0, 3.0]], name="one")
    with pytest.raises(ValueError, match="three observations"):
        effective_channel_count([[1.0, 2.0], [3.0, 4.0]], name="short")
    with pytest.raises(ValueError, match="finite"):
        effective_channel_count([[1.0, 2.0, float("nan")], [3.0, 4.0, 5.0]], name="nan")
    with pytest.raises(ValueError, match="no variance"):
        effective_channel_count([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], name="flat rows")


def test_wide_probe_matrices_are_counted_without_a_square_covariance() -> None:
    """More channels than observations is the normal array case and must still answer."""
    result = effective_channel_count(_correlated(500, 40, 6, seed=7), name="probes")
    assert result.nominal == 500
    assert result.participation_ratio < 40
    assert result.treats_channels_as_independent_by > 10.0
    assert isinstance(result.verdict(), str)
