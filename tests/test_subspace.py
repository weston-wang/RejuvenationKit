"""Identity change as a subspace: rank honesty and the identifiability test."""

from __future__ import annotations

from itertools import pairwise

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


def aged_cohort(count: int = 40) -> tuple[pd.DataFrame, np.ndarray, LinearClock]:
    """A cohort whose clock reading genuinely tracks age, for the adjudicator to defend."""
    rng = np.random.default_rng(21)
    ages = rng.uniform(20.0, 90.0, count)
    weights = rng.normal(0.0, 1.0, len(CPGS))
    direction = rng.normal(0.0, 1.0, len(CPGS))
    direction /= np.linalg.norm(direction)
    # Build betas that move along `direction` with age, so the clock correlates with it.
    base = rng.uniform(0.3, 0.7, (len(CPGS), count))
    signal = np.outer(direction, (ages - ages.mean()) / 100.0)
    frame = pd.DataFrame(
        np.clip(base + signal, 0.0, 1.0), index=CPGS, columns=[f"p{i}" for i in range(count)]
    )
    clock = clock_from(weights + 4.0 * direction, name="age-tracking clock")
    return frame, ages, clock


def test_the_adjudicator_rejects_ranks_that_absorb_age() -> None:
    """The whole point: a rank that damages the age signal is not identity."""
    from rejuvenatekit.subspace import adjudicate_subspace_rank

    cohort, ages, clock = aged_cohort()
    # Trajectories that deliberately include the cohort's own age direction, so high ranks
    # must be rejected: removing them removes age itself.
    report = adjudicate_subspace_rank(
        cohort,
        trajectories=[([f"p{i}"], [f"p{i + 20}"]) for i in range(5)],
        cpgs=CPGS,
        clock=clock,
        cohort=cohort,
        cohort_ages=ages,
        ranks=(1, 2, 3, 4, 5),
        age_retention_floor=0.9,
        name="synthetic subspace",
    )
    assert report.cohort_samples == len(ages)
    assert abs(report.baseline_correlation) > 0.5
    # Retention is NOT monotone in rank: subspaces nest, but a correlation is not a
    # monotone functional of the residual, so a later direction can restore some of what an
    # earlier one distorted. Assert what actually holds instead of assuming an ordering.
    retentions = [value for _, value, _ in report.rows]
    assert all(0.0 <= value for value in retentions)
    assert len(retentions) == 5
    # Variance captured IS monotone, because the subspaces genuinely nest.
    variances = [value for _, _, value in report.rows]
    assert all(a <= b + 1e-9 for a, b in pairwise(variances))
    # Whatever rank is chosen must itself clear the floor, or be the rank-1 fallback.
    chosen = report.chosen
    passing = dict((rank, value) for rank, value, _ in report.rows)
    assert chosen == 1 or passing[chosen] >= report.age_retention_floor
    assert "preserving" in report.verdict()


def test_the_adjudicator_guards_its_cohort() -> None:
    """A cohort too small, or misaligned with its ages, cannot adjudicate anything."""
    from rejuvenatekit.subspace import adjudicate_subspace_rank

    cohort, ages, clock = aged_cohort()
    with pytest.raises(ValueError, match="at least three aged samples"):
        adjudicate_subspace_rank(
            cohort,
            trajectories=trajectories(3),
            cpgs=CPGS,
            clock=clock,
            cohort=cohort.iloc[:, :2],
            cohort_ages=ages[:2],
            name="tiny",
        )
    with pytest.raises(ValueError, match="one age per cohort column"):
        adjudicate_subspace_rank(
            cohort,
            trajectories=trajectories(3),
            cpgs=CPGS,
            clock=clock,
            cohort=cohort,
            cohort_ages=ages[:-1],
            name="misaligned",
        )


def test_the_chosen_rank_is_the_largest_that_passes() -> None:
    """Picking the smallest passing rank would discard identity directions needlessly."""
    from rejuvenatekit.subspace import RankAdjudication

    report = RankAdjudication(
        subspace="hand-built",
        cohort_samples=656,
        baseline_correlation=0.9189,
        age_retention_floor=0.9,
        rows=((1, 0.966, 0.539), (2, 0.958, 0.847), (3, 0.812, 0.886), (4, 0.773, 0.917)),
    )
    # Ranks 1 and 2 pass the floor; the larger captures more identity, so it wins.
    assert report.chosen == 2
    assert report.captured == pytest.approx(0.847)
    assert "rank 2" in report.verdict()

    # When nothing passes, fall back to rank 1 rather than reporting no subspace at all.
    none_pass = report.model_copy(update={"age_retention_floor": 0.99})
    assert none_pass.chosen == 1
