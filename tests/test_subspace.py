"""Identity change as a subspace: rank honesty and the identifiability test."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from rejuvenatekit.reprogramming import LinearClock
from rejuvenatekit.subspace import (
    IdentitySubspace,
    SubspaceRelevance,
    SubspaceUncertainty,
    assert_axis_excludes_scored_samples,
    assert_rank_was_adjudicated_for,
    fit_identity_blind_clock,
    identity_subspace,
    propagate_subspace_uncertainty,
    require_relevant_subspace,
    subspace_identifiability,
    widen_subspace_for_uncertainty,
    width_for_energy,
)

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


def test_basis_error_is_zero_when_the_estimator_ignores_the_basis() -> None:
    """An estimator insensitive to the trajectory set has no basis uncertainty."""
    trajectories = [(["a"], ["b"]), (["c"], ["d"]), (["e"], ["f"])]
    result = propagate_subspace_uncertainty(
        lambda _: 5.0,
        trajectories=trajectories,
        sampling_error=1.0,
        draws=20,
        name="constant",
    )
    assert result.basis_error == pytest.approx(0.0)
    assert result.basis_share == pytest.approx(0.0)
    assert result.combined_error == pytest.approx(1.0)
    assert "more samples would help most" in result.verdict()


def test_basis_share_dominates_when_the_estimator_tracks_the_set() -> None:
    """An estimator that varies with the trajectory set attributes error to the basis."""
    trajectories = [([f"s{i}"], [f"e{i}"]) for i in range(8)]

    def estimator(picked: Sequence[tuple[Sequence[str], Sequence[str]]]) -> float:
        # Depends strongly on WHICH trajectories were drawn, as a real basis does.
        return float(sum(len(start[0]) * (hash(start[0][0]) % 7) for start in picked))

    result = propagate_subspace_uncertainty(
        estimator,
        trajectories=trajectories,
        sampling_error=0.01,
        draws=50,
        seed=3,
        name="varying",
    )
    assert result.basis_error > 0.0
    assert result.basis_share > 0.5
    assert "from not knowing the basis" in result.verdict()


def test_trajectories_needed_scales_with_the_basis_error() -> None:
    """A larger basis error demands more trajectories to clear zero."""
    base = SubspaceUncertainty(
        name="x",
        estimate=-3.0,
        sampling_error=0.5,
        basis_error=1.0,
        trajectories=10,
        draws=100,
    )
    worse = base.model_copy(update={"basis_error": 2.0})
    assert base.trajectories_needed() is not None
    assert worse.trajectories_needed() > base.trajectories_needed()


def test_trajectories_needed_is_none_when_sampling_error_alone_exceeds_the_estimate() -> None:
    """A sharper basis cannot rescue an estimate the sample itself cannot resolve."""
    hopeless = SubspaceUncertainty(
        name="x",
        estimate=-0.5,
        sampling_error=5.0,
        basis_error=1.0,
        trajectories=10,
        draws=100,
    )
    assert hopeless.trajectories_needed() is None
    # Sampling error dominates here, so the verdict correctly points at samples rather than
    # at the basis: a sharper basis is not what this estimate is short of.
    assert "more samples would help most" in hopeless.verdict()
    basis_bound = SubspaceUncertainty(
        name="x",
        estimate=-0.5,
        sampling_error=5.0,
        basis_error=20.0,
        trajectories=10,
        draws=100,
    )
    assert basis_bound.trajectories_needed() is None
    assert "cannot clear zero" in basis_bound.verdict()


def test_propagation_guards_its_inputs() -> None:
    """One trajectory, too few draws and a negative error are all refused."""
    with pytest.raises(ValueError, match="at least two trajectories"):
        propagate_subspace_uncertainty(
            lambda _: 1.0, trajectories=[(["a"], ["b"])], sampling_error=1.0
        )
    with pytest.raises(ValueError, match="at least two draws"):
        propagate_subspace_uncertainty(
            lambda _: 1.0,
            trajectories=[(["a"], ["b"]), (["c"], ["d"])],
            sampling_error=1.0,
            draws=1,
        )
    with pytest.raises(ValueError, match="cannot be negative"):
        propagate_subspace_uncertainty(
            lambda _: 1.0,
            trajectories=[(["a"], ["b"]), (["c"], ["d"])],
            sampling_error=-1.0,
        )


def test_propagation_reports_when_too_few_draws_succeed() -> None:
    """A mostly-failing estimator is an error, not a confident zero.

    The point estimate is computed before any resampling, so an estimator that cannot run at
    all raises its own error rather than being masked as a draw shortfall. What this guards is
    the case that matters: the full set works, but resampled sets mostly do not.
    """

    def fails_on_duplicates(
        picked: Sequence[tuple[Sequence[str], Sequence[str]]],
    ) -> float:
        if len({tuple(start) for start, _ in picked}) < len(picked):
            raise ValueError("degenerate resample")
        return 1.0

    with pytest.raises(ValueError, match="too few to estimate"):
        propagate_subspace_uncertainty(
            fails_on_duplicates,
            # Eight trajectories: only 8!/8**8, about 0.2 per cent, of bootstrap resamples
            # are all-distinct, so the draw shortfall is reached deterministically.
            trajectories=[([f"s{index}"], [f"e{index}"]) for index in range(8)],
            sampling_error=1.0,
            draws=20,
        )

    def never_runs(_: Sequence[tuple[Sequence[str], Sequence[str]]]) -> float:
        raise ValueError("no basis at all")

    # Surfaced directly, not masked: the cause is more useful than a draw count.
    with pytest.raises(ValueError, match="no basis at all"):
        propagate_subspace_uncertainty(
            never_runs,
            trajectories=[(["a"], ["b"]), (["c"], ["d"])],
            sampling_error=1.0,
            draws=20,
        )


def test_a_rank_adjudicated_for_another_set_is_refused() -> None:
    """A rank chosen for fifteen trajectories may not be applied to twenty-three."""
    frame = profiles(24)
    paths = trajectories(4)
    subspace = identity_subspace(frame, trajectories=paths[:2], cpgs=CPGS, rank=2, name="stale")
    # The set the rank was adjudicated for is honoured.
    assert_rank_was_adjudicated_for(subspace, trajectories=paths[:2], adjudicated_for=2)
    # A larger set is refused rather than silently inheriting the rank.
    with pytest.raises(ValueError, match="must be adjudicated together"):
        assert_rank_was_adjudicated_for(subspace, trajectories=paths, adjudicated_for=2)


def test_an_irrelevant_subspace_is_refused_however_well_it_preserves_age() -> None:
    """Age retention cannot rescue a subspace that removes none of the movement."""
    # The differentiation-only basis measured in docs: 16% of movement, 0.999 age retention.
    wrong = SubspaceRelevance(
        name="differentiation basis",
        total_movement=-21.99,
        identity_movement=-3.52,
    )
    assert wrong.identity_share == pytest.approx(0.160, abs=0.005)
    assert not wrong.relevant
    assert "not removing this contrast's identity change" in wrong.verdict()
    with pytest.raises(ValueError, match="whole effect under another name"):
        require_relevant_subspace(wrong)


def test_a_matched_subspace_passes_relevance() -> None:
    """A basis accounting for most of the movement yields a meaningful residual."""
    matched = SubspaceRelevance(
        name="de-differentiation basis",
        total_movement=-21.99,
        identity_movement=-19.33,
    )
    assert matched.identity_share == pytest.approx(0.879, abs=0.005)
    assert matched.relevant
    assert "so what is left is a retained estimate" in matched.verdict()
    require_relevant_subspace(matched)


def test_relevance_is_a_ratio_of_means_not_a_mean_of_ratios() -> None:
    """A zero total movement reports no share rather than dividing by it."""
    empty = SubspaceRelevance(name="nothing moved", total_movement=0.0, identity_movement=0.0)
    assert empty.identity_share == 0.0
    assert not empty.relevant


def _aged_cohort(samples: int = 60) -> tuple[pd.DataFrame, dict[str, float]]:
    """A cohort whose methylation carries an age signal plus an identity direction."""
    rng = np.random.default_rng(31)
    ages = rng.uniform(20.0, 90.0, samples)
    age_axis = np.zeros(len(CPGS))
    age_axis[:30] = 0.002
    identity_axis = np.zeros(len(CPGS))
    identity_axis[20:60] = 0.05
    matrix = rng.uniform(0.4, 0.6, (len(CPGS), samples))
    for index, age in enumerate(ages):
        matrix[:, index] += age_axis * age + identity_axis * rng.normal(0.0, 1.0)
    frame = pd.DataFrame(
        np.clip(matrix, 0.01, 0.99),
        index=CPGS,
        columns=[f"a{index}" for index in range(samples)],
    )
    return frame, {f"a{index}": float(age) for index, age in enumerate(ages)}


def _identity_direction_subspace(frame: pd.DataFrame) -> IdentitySubspace:
    """A subspace spanning the identity direction planted in the cohort."""
    paths = []
    for index in range(4):
        start, end = f"t{index}s", f"t{index}e"
        frame[start] = 0.5
        frame[end] = 0.5
        frame.loc[CPGS[20:60], end] = 0.55
        paths.append(([start], [end]))
    return identity_subspace(frame, trajectories=paths, cpgs=CPGS, rank=1, name="planted")


def test_the_constrained_clock_is_blind_to_the_subspace() -> None:
    """The fitted weight vector has no component in the identity subspace."""
    frame, ages = _aged_cohort()
    subspace = _identity_direction_subspace(frame)
    fitted = fit_identity_blind_clock(
        frame, ages=ages, subspace=subspace, penalty=1.0, name="blind"
    )
    assert fitted.blind
    assert fitted.identity_response < 1e-8
    # The unconstrained fit is not blind, which is why the constraint is worth imposing.
    assert fitted.unconstrained_response > fitted.identity_response
    assert "blind to a rank-1 identity subspace" in fitted.verdict()


def test_the_constrained_clock_still_reads_age() -> None:
    """Blindness is only useful if the clock survives it."""
    frame, ages = _aged_cohort()
    subspace = _identity_direction_subspace(frame)
    fitted = fit_identity_blind_clock(
        frame, ages=ages, subspace=subspace, penalty=1.0, name="blind"
    )
    assert fitted.held_out_correlation > 0.5
    assert fitted.held_out_error < 25.0


def test_the_blind_clock_guards_its_inputs() -> None:
    """Too few folds, too few CpGs and too few samples are each refused."""
    frame, ages = _aged_cohort(samples=60)
    subspace = _identity_direction_subspace(frame)
    with pytest.raises(ValueError, match="at least two folds"):
        fit_identity_blind_clock(
            frame, ages=ages, subspace=subspace, penalty=1.0, name="x", folds=1
        )
    with pytest.raises(ValueError, match="fewer than two CpGs"):
        fit_identity_blind_clock(
            frame.drop(index=CPGS), ages=ages, subspace=subspace, penalty=1.0, name="x"
        )
    with pytest.raises(ValueError, match="too few for"):
        fit_identity_blind_clock(
            frame,
            ages={key: ages[key] for key in list(ages)[:4]},
            subspace=subspace,
            penalty=1.0,
            name="x",
        )


def test_widening_covers_more_than_the_nominal_subspace() -> None:
    """The widened basis spans the nominal one and then some."""
    frame = profiles(24)
    paths = trajectories(5)
    nominal = identity_subspace(frame, trajectories=paths, cpgs=CPGS, rank=2, name="nominal")
    widened = widen_subspace_for_uncertainty(
        frame, trajectories=paths, cpgs=CPGS, rank=2, width=5, draws=20, name="wide"
    )
    assert widened.rank == 5
    assert widened.rank > nominal.rank
    # Everything the nominal null blocked, the widened null still blocks.
    residual = nominal.matrix() - widened.matrix() @ (widened.matrix().T @ nominal.matrix())
    assert float(np.linalg.norm(residual)) < 1e-8


def test_a_narrower_width_than_the_rank_is_refused() -> None:
    """Widening means widening; a narrower null is a different thing entirely."""
    frame = profiles(24)
    paths = trajectories(5)
    with pytest.raises(ValueError, match="narrowing rather than a widening"):
        widen_subspace_for_uncertainty(
            frame, trajectories=paths, cpgs=CPGS, rank=3, width=2, draws=5, name="x"
        )
    with pytest.raises(ValueError, match="exceeds the"):
        widen_subspace_for_uncertainty(
            frame,
            trajectories=paths,
            cpgs=CPGS[:4],
            rank=2,
            width=99,
            draws=5,
            name="x",
        )
    with pytest.raises(ValueError, match="at least two draws"):
        widen_subspace_for_uncertainty(
            frame, trajectories=paths, cpgs=CPGS, rank=2, width=4, draws=1, name="x"
        )


def test_a_clock_can_be_fitted_against_a_widened_null() -> None:
    """The widened subspace is a drop-in constraint for the blind clock."""
    frame, ages = _aged_cohort()
    subspace = _identity_direction_subspace(frame)
    paths = [([f"t{index}s"], [f"t{index}e"]) for index in range(4)]
    widened = widen_subspace_for_uncertainty(
        frame, trajectories=paths, cpgs=CPGS, rank=1, width=3, draws=10, name="wide"
    )
    fitted = fit_identity_blind_clock(
        frame, ages=ages, subspace=widened, penalty=1.0, name="robust"
    )
    assert fitted.blind
    assert fitted.subspace_rank == 3
    # Blind to the nominal direction too, since the widened null contains it.
    weights = np.array([weight for _, weight in fitted.clock.coefficients])
    nominal_basis = subspace.matrix()
    leak = float(np.linalg.norm(nominal_basis.T @ weights) / np.linalg.norm(weights))
    assert leak < 1e-6


def test_width_is_chosen_from_the_spectrum_not_the_answer() -> None:
    """Width comes from cumulative energy, decided before any contrast is read."""
    frame = profiles(24)
    widened = widen_subspace_for_uncertainty(
        frame, trajectories=trajectories(5), cpgs=CPGS, rank=2, width=8, draws=20, name="w"
    )
    narrow = width_for_energy(widened, energy=0.5)
    broad = width_for_energy(widened, energy=0.999)
    assert 1 <= narrow <= broad <= widened.rank
    # A stricter energy target never asks for a narrower null.
    assert width_for_energy(widened, energy=0.9) >= width_for_energy(widened, energy=0.6)


def test_an_impossible_energy_target_is_refused() -> None:
    """An energy outside (0, 1] is not a target, and an empty spectrum cannot answer."""
    frame = profiles(24)
    widened = widen_subspace_for_uncertainty(
        frame, trajectories=trajectories(5), cpgs=CPGS, rank=2, width=4, draws=10, name="w"
    )
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="energy must lie"):
            width_for_energy(widened, energy=bad)
    empty = widened.model_copy(update={"spectrum": ()})
    with pytest.raises(ValueError, match="carries no spectrum"):
        width_for_energy(empty)
    flat = widened.model_copy(update={"spectrum": (0.0, 0.0)})
    with pytest.raises(ValueError, match="carries no energy"):
        width_for_energy(flat)


def test_scoring_a_sample_on_an_axis_it_built_is_refused() -> None:
    """The GSE156557 circularity: controls that define the axis cannot be scored on it."""
    controls = ["old1", "old2", "old3", "old4", "old5"]
    with pytest.raises(ValueError, match="circular"):
        assert_axis_excludes_scored_samples(
            ["young1", "young2", *controls], controls, name="age axis"
        )
    # Treated animals that took no part in building the axis are fine.
    assert_axis_excludes_scored_samples(
        ["young1", "young2", *controls], ["oskm1", "oskm2"], name="age axis"
    )


def test_the_refusal_names_the_overlapping_samples() -> None:
    """A refusal that does not say which samples overlap is not actionable."""
    with pytest.raises(ValueError, match="old3"):
        assert_axis_excludes_scored_samples(["old3", "young1"], ["old3"])
    with pytest.raises(ValueError, match=r"\.\.\."):
        assert_axis_excludes_scored_samples(
            [f"s{index}" for index in range(9)], [f"s{index}" for index in range(9)]
        )
