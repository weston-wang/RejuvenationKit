"""Identity change as a subspace: rank honesty and the identifiability test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rejuvenatekit.reprogramming import LinearClock
from rejuvenatekit.subspace import identity_subspace, subspace_identifiability

CPGS = [f"cg{index:08d}" for index in range(120)]


def profiles(columns: int = 24) -> pd.DataFrame:
    """A beta-valued matrix wide enough to carve several trajectories out of."""
    rng = np.random.default_rng(5)
    return pd.DataFrame(
        rng.uniform(0.2, 0.8, (len(CPGS), columns)),
        index=CPGS,
        columns=[f"s{index}" for index in range(columns)],
    )


def clock_from(vector: np.ndarray, name: str = "clock") -> LinearClock:
    """Wrap a weight vector as a clock over the full CpG set."""
    return LinearClock(
        name=name,
        coefficients=tuple(zip(CPGS, vector.tolist(), strict=True)),
        intercept=0.0,
        transform="identity",
    )


def trajectories(count: int = 5) -> list[tuple[list[str], list[str]]]:
    """Origin/target column pairs standing in for independent protocols."""
    return [([f"s{index}"], [f"s{index + 12}"]) for index in range(count)]


def test_rank_cannot_exceed_the_trajectories_that_estimated_it() -> None:
    """A subspace cannot hold more directions than the contrasts it was built from."""
    with pytest.raises(ValueError, match="exceeds the 3 trajectories"):
        identity_subspace(
            profiles(), trajectories=trajectories(3), cpgs=CPGS, rank=4, name="overreach"
        )


def test_the_spectrum_reports_how_much_each_direction_carries() -> None:
    """A reader must be able to see whether the chosen rank is honest."""
    full = identity_subspace(
        profiles(), trajectories=trajectories(5), cpgs=CPGS, rank=5, name="full"
    )
    assert full.rank == 5
    assert full.explained == pytest.approx(1.0)
    partial = identity_subspace(
        profiles(), trajectories=trajectories(5), cpgs=CPGS, rank=1, name="partial"
    )
    # Rank one keeps strictly less of the trajectory variance than the full basis.
    assert 0.0 < partial.explained < 1.0
    # The spectrum is reported in full regardless of the rank kept, so the shortfall shows.
    assert len(partial.spectrum) == 5


def test_a_clock_inside_the_subspace_is_not_identifiable() -> None:
    """The whole point: a clock the interference spans cannot measure past it."""
    subspace = identity_subspace(
        profiles(), trajectories=trajectories(4), cpgs=CPGS, rank=2, name="interference"
    )
    inside = clock_from(subspace.matrix()[:, 0], name="clock inside the subspace")
    report = subspace_identifiability(inside, subspace)
    assert report.surviving_fraction == pytest.approx(0.0, abs=1e-9)
    assert not report.identifiable
    assert "identifiability failure" in report.verdict()
    assert "no sample size" in report.verdict()


def test_a_clock_orthogonal_to_the_subspace_survives_intact() -> None:
    """Cancellation costs nothing when the clock does not overlap the interference."""
    subspace = identity_subspace(
        profiles(), trajectories=trajectories(4), cpgs=CPGS, rank=2, name="interference"
    )
    rng = np.random.default_rng(9)
    basis = subspace.matrix()
    vector = rng.normal(0.0, 1.0, len(CPGS))
    vector -= basis @ (basis.T @ vector)
    report = subspace_identifiability(clock_from(vector, name="orthogonal"), subspace)
    assert report.surviving_fraction == pytest.approx(1.0, abs=1e-9)
    assert report.identifiable
    assert report.effective_gain_loss == pytest.approx(0.0, abs=1e-9)


def test_surviving_fraction_falls_as_rank_rises() -> None:
    """More interference directions can only take more of the clock away, never less."""
    rng = np.random.default_rng(13)
    clock = clock_from(rng.normal(0.0, 1.0, len(CPGS)), name="generic")
    previous = 1.1
    for rank in (1, 2, 3, 4):
        subspace = identity_subspace(
            profiles(), trajectories=trajectories(4), cpgs=CPGS, rank=rank, name=f"r{rank}"
        )
        surviving = subspace_identifiability(clock, subspace).surviving_fraction
        assert surviving <= previous + 1e-9
        previous = surviving


def test_identifiability_needs_shared_cpgs_and_a_nonzero_clock() -> None:
    """Guard the inputs rather than returning a meaningless fraction."""
    subspace = identity_subspace(
        profiles(), trajectories=trajectories(3), cpgs=CPGS, rank=1, name="interference"
    )
    elsewhere = LinearClock(
        name="disjoint",
        coefficients=(("cg99999001", 1.0), ("cg99999002", 1.0)),
        intercept=0.0,
        transform="identity",
    )
    with pytest.raises(ValueError, match="at least two CpGs shared"):
        subspace_identifiability(elsewhere, subspace)
    # An all-zero clock is refused one layer up, by LinearClock itself, so the guard in
    # subspace_identifiability is unreachable through the public type. Assert where the
    # protection actually lives rather than asserting a branch that cannot be entered.
    with pytest.raises(ValueError):
        clock_from(np.zeros(len(CPGS)), name="zero")


def test_a_trajectory_needs_both_endpoints() -> None:
    """A one-sided contrast is not a direction."""
    with pytest.raises(ValueError, match="both origin and target"):
        identity_subspace(profiles(), trajectories=[(["s0"], [])], cpgs=CPGS, rank=1, name="half")
