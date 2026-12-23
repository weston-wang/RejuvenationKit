"""Manifold departure, and the coherence control that makes it mean anything."""

from __future__ import annotations

import numpy as np
import pytest

from rejuvenatekit import manifold_departure


def _arm(
    n: int,
    channels: int,
    scale: float,
    seed: int,
    shared: np.ndarray | None = None,
    weight: float = 0.0,
) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    block = rng.normal(scale=scale, size=(n, channels))
    if shared is not None:
        block = block + weight * shared
    return block.tolist()


def test_a_noisier_arm_is_not_a_departure() -> None:
    """The 4F failure mode: distance rises, direction is not shared, so it is noise."""
    result = manifold_departure(
        _arm(9, 40, 3.0, seed=1),
        _arm(11, 40, 1.0, seed=2),
        manifold_rank=16,
        reference_size=80,
        draws=4000,
        seed=3,
        name="noisier arm",
    )
    assert result.distance_change > 0
    assert result.distance_p_value < 0.05
    assert not result.shares_a_direction
    assert not result.departed
    verdict = result.verdict()
    assert "NOT A DEPARTURE" in verdict
    assert "added noise" in verdict


def test_a_shared_direction_is_a_departure() -> None:
    """A real unnatural state moves every treated subject the same way."""
    rng = np.random.default_rng(4)
    shared = rng.normal(size=40)
    result = manifold_departure(
        _arm(9, 40, 1.0, seed=5, shared=shared, weight=3.0),
        _arm(11, 40, 1.0, seed=6),
        manifold_rank=16,
        reference_size=80,
        draws=4000,
        seed=7,
        name="shared state",
    )
    assert result.treated_coherence > result.control_coherence
    assert result.shares_a_direction
    assert result.departed
    assert "moved there together" in result.verdict()


def test_no_change_is_reported_as_no_departure() -> None:
    """Two arms drawn the same way must not read as a departure."""
    result = manifold_departure(
        _arm(10, 40, 1.0, seed=8),
        _arm(10, 40, 1.0, seed=9),
        manifold_rank=16,
        reference_size=80,
        draws=4000,
        seed=10,
        name="null",
    )
    assert not result.departed
    assert result.distance_p_value > 0.05


def test_the_fraction_is_relative_to_the_control_arm() -> None:
    """A departure is reported against the control arm's own distance, not in raw units."""
    result = manifold_departure(
        _arm(9, 40, 2.0, seed=11),
        _arm(11, 40, 1.0, seed=12),
        manifold_rank=16,
        reference_size=80,
        draws=2000,
        seed=13,
        name="fraction",
    )
    assert result.control_distance > 0
    assert result.distance_change_fraction == pytest.approx(
        result.distance_change / result.control_distance
    )


def test_it_refuses_input_it_cannot_judge() -> None:
    """Shape, arm size, channel agreement, finiteness and rank are all checked."""
    good_t, good_c = _arm(5, 10, 1.0, seed=14), _arm(5, 10, 1.0, seed=15)
    kw = {"manifold_rank": 4, "reference_size": 40, "draws": 200}
    with pytest.raises(ValueError, match="subjects by channels"):
        manifold_departure([1.0, 2.0], good_c, **kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="three treated"):
        manifold_departure(_arm(2, 10, 1.0, seed=16), good_c, **kw)
    with pytest.raises(ValueError, match="three control"):
        manifold_departure(good_t, _arm(2, 10, 1.0, seed=17), **kw)
    with pytest.raises(ValueError, match="same number of channels"):
        manifold_departure(good_t, _arm(5, 7, 1.0, seed=18), **kw)
    with pytest.raises(ValueError, match="treated residuals must all be finite"):
        bad = _arm(5, 10, 1.0, seed=19)
        bad[0][0] = float("inf")
        manifold_departure(bad, good_c, **kw)
    with pytest.raises(ValueError, match="rank must be at least one"):
        manifold_departure(good_t, good_c, manifold_rank=0, reference_size=40, draws=200)
    with pytest.raises(ValueError, match="needs more than"):
        manifold_departure(good_t, good_c, manifold_rank=40, reference_size=40, draws=200)
