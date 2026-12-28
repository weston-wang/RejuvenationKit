from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy.optimize import minimize

from rejuvenatekit.confounding import (
    ConfounderBound,
    assert_retained_survives_confounding,
    bound_unmeasured_confounding,
    confounder_detectability,
    rank_candidate_confounders,
)
from rejuvenatekit.reprogramming import (
    LinearClock,
    decompose_contrast_subspace,
    identity_subspace,
)

CPGS = tuple(f"cg{index:08d}" for index in range(40))


def linear_clock(seed: int = 0, transform: str = "identity") -> LinearClock:
    random = np.random.default_rng(seed)
    weights = random.normal(0, 0.1, len(CPGS))
    return LinearClock(
        name="test clock",
        coefficients=tuple(zip(CPGS, (float(value) for value in weights), strict=True)),
        intercept=0.5,
        transform=transform,  # type: ignore[arg-type]
    )


def subspace_frame(
    directions: dict[str, np.ndarray],
    origin: np.ndarray,
    *,
    noise: float = 0.0,
    seed: int = 5,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    random = np.random.default_rng(seed)
    columns: dict[str, np.ndarray] = {}
    specification: list[dict[str, object]] = []
    for name, vector in directions.items():
        origins, targets = [], []
        for index in range(2):
            label = f"{name}_origin{index}"
            origins.append(label)
            columns[label] = origin + random.normal(0, noise, len(origin))
        for index in range(2):
            label = f"{name}_target{index}"
            targets.append(label)
            columns[label] = origin + vector + random.normal(0, noise, len(origin))
        specification.append({"name": name, "origin": origins, "target": targets})
    return pd.DataFrame(columns, index=list(CPGS)), specification


def build_case(
    *,
    transform: str = "identity",
    retained: float = 0.08,
    seed: int = 11,
    noise: float = 0.0,
    replicate_pairs: tuple[tuple[str, str], ...] = (),
) -> tuple[LinearClock, object, pd.Series, pd.Series, np.ndarray]:
    """Build a clock, a two-direction subspace and a contrast with a retained part."""
    random = np.random.default_rng(seed)
    clock = linear_clock(transform=transform)
    origin = random.uniform(0.3, 0.7, len(CPGS))
    pluripotency = random.normal(0, 0.1, len(CPGS))
    culture = random.normal(0, 0.1, len(CPGS))
    frame, specification = subspace_frame(
        {"pluripotency": pluripotency, "culture": culture}, origin, noise=noise
    )
    if replicate_pairs:
        for first, second in replicate_pairs:
            frame[first] = origin + random.normal(0, noise, len(origin))
            frame[second] = origin + random.normal(0, noise, len(origin))
    subspace = identity_subspace(
        frame, directions=specification, cpgs=clock.cpgs, replicate_pairs=replicate_pairs
    )
    # A retained part that the subspace cannot explain: orthogonal to both directions
    # and scaled so the clock reads exactly ``retained`` from it. Its own generator keeps
    # it identical across cases that differ only in how many reference samples they draw.
    weights = clock.weights(CPGS)
    basis = np.column_stack([pluripotency, culture])

    def off_subspace(vector: np.ndarray) -> np.ndarray:
        return vector - basis @ np.linalg.lstsq(basis, vector, rcond=None)[0]

    readable = off_subspace(weights)
    unit = readable / float(np.linalg.norm(readable))
    extra = off_subspace(np.random.default_rng(seed + 1000).normal(0, 0.05, len(CPGS)))
    extra -= unit * float(unit @ extra)
    extra += unit * (retained / float(np.linalg.norm(readable)))
    moved = origin + 0.2 * pluripotency + 0.3 * culture + extra
    control = pd.Series(origin, index=list(CPGS))
    treated = pd.Series(moved, index=list(CPGS))
    return clock, subspace, control, treated, origin


def test_bounded_confounder_erases_the_retained_reading_exactly() -> None:
    clock, subspace, control, treated, _ = build_case()
    bound = bound_unmeasured_confounding(
        clock, subspace, control=control, treated=treated, label="day 15"
    )
    assert bound.retained_years != pytest.approx(0.0, abs=1e-6)
    corrected = treated - bound.as_series() * bound.required_norm_unmeasured
    split = decompose_contrast_subspace(
        clock, subspace, control=control, treated=corrected, label="day 15", unit="u"
    )
    assert split.retained_years == pytest.approx(0.0, abs=1e-9)


def test_the_least_favourable_direction_is_orthogonal_to_every_measured_one() -> None:
    clock, subspace, control, treated, _ = build_case()
    bound = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    direction = bound.as_series().to_numpy(dtype=np.float64)
    matrix = subspace.matrix([name for name, _ in bound.direction])
    assert np.allclose(matrix.T @ direction, 0.0, atol=1e-10)
    assert bound.required_norm_unmeasured >= bound.required_norm - 1e-12


def test_no_direction_of_that_size_does_better_than_the_closed_form() -> None:
    clock, subspace, control, treated, _ = build_case(seed=17)
    bound = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    shared = [name for name, _ in bound.direction]
    weights = clock.weights(shared)
    matrix = subspace.matrix(shared)
    gram = np.asarray(subspace.gram, dtype=np.float64)
    functional = weights - matrix @ np.linalg.solve(gram, matrix.T @ weights)
    raw_gram = np.asarray(subspace.raw_gram, dtype=np.float64)
    projector = matrix @ np.linalg.solve(raw_gram, matrix.T)
    best = abs(float(functional @ bound.as_series().to_numpy(dtype=np.float64)))

    random = np.random.default_rng(23)
    for _ in range(2000):
        candidate = random.normal(0, 1, len(shared))
        candidate -= projector @ candidate
        candidate /= np.linalg.norm(candidate)
        assert abs(float(functional @ candidate)) <= best + 1e-9

    def negative_reach(vector: np.ndarray) -> float:
        orthogonal = vector - projector @ vector
        norm = float(np.linalg.norm(orthogonal))
        if norm == 0.0:
            return 0.0
        return -abs(float(functional @ orthogonal)) / norm

    start = random.normal(0, 1, len(shared))
    result = minimize(negative_reach, start, method="Nelder-Mead", options={"maxiter": 20000})
    assert -float(result.fun) <= best + 1e-6


def test_a_target_above_zero_needs_a_smaller_confounder_and_lands_on_it() -> None:
    clock, subspace, control, treated, _ = build_case(transform="horvath_anti_log")
    full = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    target = full.retained_years / 2
    partial = bound_unmeasured_confounding(
        clock, subspace, control=control, treated=treated, target_retained_years=target
    )
    assert partial.required_norm_unmeasured < full.required_norm_unmeasured
    corrected = treated - partial.as_series() * partial.required_norm_unmeasured
    split = decompose_contrast_subspace(
        clock, subspace, control=control, treated=corrected, label="x", unit="u"
    )
    assert split.retained_years == pytest.approx(target, abs=1e-9)


def test_shares_and_noise_multiple_describe_the_same_requirement() -> None:
    replicates = (("rep_a", "rep_b"), ("rep_c", "rep_d"))
    clock, subspace, control, treated, _ = build_case(
        noise=0.004, replicate_pairs=replicates, retained=0.02
    )
    bound = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    assert bound.noise_sd_per_cpg is not None
    assert bound.noise_multiple == pytest.approx(bound.rms_per_cpg / bound.noise_sd_per_cpg)
    assert bound.share_of_contrast == pytest.approx(
        bound.required_norm_unmeasured / bound.contrast_norm
    )
    assert bound.share_of_unexplained is not None
    assert bound.share_of_unexplained >= bound.share_of_contrast
    assert abs(bound.cosine_with_clock) <= 1.0


def test_a_larger_retained_effect_needs_a_proportionally_larger_confounder() -> None:
    small = build_case(retained=0.02, seed=31)
    large = build_case(retained=0.08, seed=31)
    first = bound_unmeasured_confounding(small[0], small[1], control=small[2], treated=small[3])
    second = bound_unmeasured_confounding(large[0], large[1], control=large[2], treated=large[3])
    assert second.required_norm_unmeasured == pytest.approx(
        4 * first.required_norm_unmeasured, rel=1e-6
    )


def test_a_clock_inside_the_subspace_has_no_retained_term_to_confound() -> None:
    random = np.random.default_rng(41)
    clock = linear_clock()
    origin = random.uniform(0.3, 0.7, len(CPGS))
    weights = clock.weights(CPGS)
    frame, specification = subspace_frame({"pluripotency": weights * 0.5}, origin)
    subspace = identity_subspace(frame, directions=specification, cpgs=clock.cpgs)
    control = pd.Series(origin, index=list(CPGS))
    treated = pd.Series(origin + 0.2 * weights, index=list(CPGS))
    with pytest.raises(ValueError, match="lies inside subspace"):
        bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)


def test_an_identical_pair_of_profiles_is_refused() -> None:
    clock, subspace, control, _, _ = build_case()
    with pytest.raises(ValueError, match="identically zero"):
        bound_unmeasured_confounding(clock, subspace, control=control, treated=control)


def test_detectability_rises_with_samples_and_needs_a_noise_estimate() -> None:
    replicates = (("rep_a", "rep_b"),)
    clock, subspace, control, treated, _ = build_case(
        noise=0.015, replicate_pairs=replicates, retained=0.005
    )
    bound = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    small = confounder_detectability(bound, control_samples=3, treated_samples=3)
    big = confounder_detectability(bound, control_samples=30, treated_samples=30)
    assert big.power > small.power
    assert big.standard_error < small.standard_error
    assert big.degrees_of_freedom == 58
    assert isinstance(big.would_have_been_seen, bool)
    with pytest.raises(ValueError, match="at least two samples"):
        confounder_detectability(bound, control_samples=1, treated_samples=3)


def test_detectability_without_any_noise_estimate_is_refused() -> None:
    clock, subspace, control, treated, _ = build_case()
    bound = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    assert bound.noise_sd_per_cpg is None
    with pytest.raises(ValueError, match="positive per-CpG noise SD"):
        confounder_detectability(bound, control_samples=5, treated_samples=5)
    supplied = confounder_detectability(
        bound, control_samples=5, treated_samples=5, noise_sd_per_cpg=0.02
    )
    assert 0.0 <= supplied.power <= 1.0


def test_candidate_ranking_puts_the_cheapest_direction_first() -> None:
    clock, subspace, control, treated, _ = build_case(seed=53)
    bound = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    worst = bound.as_series()
    random = np.random.default_rng(59)
    harmless = pd.Series(random.normal(0, 0.1, len(CPGS)), index=list(CPGS))
    candidates = pd.DataFrame(
        {
            "worst case": worst * bound.required_norm_unmeasured * 2,
            "something else": harmless,
        }
    )
    ranking = rank_candidate_confounders(
        clock, subspace, control=control, treated=treated, candidates=candidates
    )
    assert ranking.most_dangerous.name == "worst case"
    assert ranking.most_dangerous.multiple_of_supplied == pytest.approx(0.5, rel=1e-6)
    assert abs(ranking.most_dangerous.cosine_with_least_favourable) == pytest.approx(1.0, rel=1e-9)
    assert (
        ranking.jointly_required_norm
        <= min(item.required_norm for item in ranking.candidates) + 1e-12
    )
    assert ranking.span_coverage <= 1.0
    assert ranking.candidates[1].required_norm > bound.required_norm_unmeasured


def test_candidate_ranking_rejects_gaps_and_empty_directions() -> None:
    clock, subspace, control, treated, _ = build_case()
    partial = pd.DataFrame({"short": np.zeros(len(CPGS) - 1)}, index=list(CPGS[:-1]))
    with pytest.raises(ValueError, match="does not cover"):
        rank_candidate_confounders(
            clock, subspace, control=control, treated=treated, candidates=partial
        )
    empty = pd.DataFrame({"flat": np.zeros(len(CPGS))}, index=list(CPGS))
    with pytest.raises(ValueError, match="identically zero"):
        rank_candidate_confounders(
            clock, subspace, control=control, treated=treated, candidates=empty
        )


def test_a_candidate_inside_the_measured_directions_is_named() -> None:
    clock, subspace, control, treated, _ = build_case(seed=61)
    matrix = subspace.matrix(CPGS)
    weights = clock.weights(CPGS)
    gram = np.asarray(subspace.gram, dtype=np.float64)
    functional = weights - matrix @ np.linalg.solve(gram, matrix.T @ weights)
    candidate = matrix[:, 0].copy()
    candidate -= functional * float(functional @ candidate) / float(functional @ functional)
    candidates = pd.DataFrame({"absorbed": candidate}, index=list(CPGS))
    with pytest.raises(ValueError, match="no effect on the retained term"):
        rank_candidate_confounders(
            clock, subspace, control=control, treated=treated, candidates=candidates
        )


def test_the_gate_refuses_a_claim_that_hides_under_assay_noise() -> None:
    replicates = (("rep_a", "rep_b"),)
    clock, subspace, control, treated, _ = build_case(
        noise=0.02, replicate_pairs=replicates, retained=0.002
    )
    bound = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    assert bound.hides_under_assay_noise
    with pytest.raises(ValueError, match="per-CpG assay noise"):
        assert_retained_survives_confounding(bound)
    assert_retained_survives_confounding(bound, minimum_noise_multiple=0.0)


def test_the_gate_can_require_a_share_of_the_unexplained_movement() -> None:
    clock, subspace, control, treated, _ = build_case(retained=0.01, seed=67)
    bound = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    assert bound.share_of_unexplained is not None
    with pytest.raises(ValueError, match="unexplained"):
        assert_retained_survives_confounding(
            bound, minimum_share_of_unexplained=bound.share_of_unexplained + 0.01
        )
    assert_retained_survives_confounding(
        bound, minimum_share_of_unexplained=bound.share_of_unexplained - 0.01
    )


def test_a_bound_cannot_claim_an_unmeasured_floor_below_the_general_one() -> None:
    clock, subspace, control, treated, _ = build_case()
    bound = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    payload = bound.model_dump()
    payload["required_norm_unmeasured"] = payload["required_norm"] / 2
    with pytest.raises(ValidationError, match="cannot be below"):
        ConfounderBound(**payload)
    payload = bound.model_dump()
    payload["direction"] = (payload["direction"][0], payload["direction"][0])
    with pytest.raises(ValidationError, match="each CpG once"):
        ConfounderBound(**payload)


def test_a_negative_retained_reading_is_erased_by_the_opposite_direction() -> None:
    clock, subspace, control, treated, _ = build_case(retained=-0.06, seed=71)
    bound = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    assert bound.retained_years < 0
    corrected = treated - bound.as_series() * bound.required_norm_unmeasured
    split = decompose_contrast_subspace(
        clock, subspace, control=control, treated=corrected, label="x", unit="u"
    )
    assert split.retained_years == pytest.approx(0.0, abs=1e-9)


def test_a_target_below_zero_costs_more_than_erasing_the_reading() -> None:
    clock, subspace, control, treated, _ = build_case(
        transform="horvath_anti_log", retained=0.05, seed=73
    )
    erased = bound_unmeasured_confounding(clock, subspace, control=control, treated=treated)
    overshot = bound_unmeasured_confounding(
        clock, subspace, control=control, treated=treated, target_retained_years=-1.0
    )
    assert overshot.required_norm_unmeasured > erased.required_norm_unmeasured
    corrected = treated - overshot.as_series() * overshot.required_norm_unmeasured
    split = decompose_contrast_subspace(
        clock, subspace, control=control, treated=corrected, label="x", unit="u"
    )
    assert split.retained_years == pytest.approx(-1.0, abs=1e-9)


def test_an_empty_candidate_frame_is_refused() -> None:
    clock, subspace, control, treated, _ = build_case()
    with pytest.raises(ValueError, match="at least one candidate direction"):
        rank_candidate_confounders(
            clock,
            subspace,
            control=control,
            treated=treated,
            candidates=pd.DataFrame(index=list(CPGS)),
        )
