"""The guarded entry point must reproduce the long chain and refuse where it should."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rejuvenatekit.assessment import (
    assert_one_row_per_subject,
    assess_in_vivo_experiment,
    assess_reprogramming_experiment,
    check_arm_balance,
)
from rejuvenatekit.clock_fitting import ClockResolution
from rejuvenatekit.reprogramming import LinearClock
from rejuvenatekit.subspace import IdentitySubspace, identity_subspace

CPGS = [f"cg{index:08d}" for index in range(40)]


def clock(transform: str = "horvath_anti_log") -> LinearClock:
    """A small clock whose weights sum to something a beta matrix can move."""
    rng = np.random.default_rng(7)
    weights = rng.normal(0.0, 0.05, len(CPGS))
    return LinearClock(
        name="test clock",
        coefficients=tuple(zip(CPGS, weights.tolist(), strict=True)),
        intercept=0.3,
        transform=transform,  # type: ignore[arg-type]
    )


def resolution(slope: float = 0.8, *, spread: float = 20.0) -> ClockResolution:
    """A resolution record with a settable slope, for the guards that read it."""
    return ClockResolution(
        name="test clock",
        samples=20,
        age_window=(40.0, 70.0),
        slope=slope,
        slope_standard_error=0.1,
        held_out_error=4.0,
        bias=0.0,
        acceleration_sd=5.0,
        chronological_spread=spread,
    )


def profiles(columns: list[str], *, scale: float = 1.0) -> pd.DataFrame:
    """A beta matrix, optionally scaled out of the unit interval to break guard zero."""
    rng = np.random.default_rng(11)
    values = rng.uniform(0.1, 0.9, (len(CPGS), len(columns))) * scale
    return pd.DataFrame(values, index=CPGS, columns=columns)


def design(donors: int = 6) -> dict[str, list[str] | list[float]]:
    """A paired within-donor design of the shape the entry point expects."""
    treated = [f"t{index}" for index in range(donors)]
    control = [f"c{index}" for index in range(donors)]
    return {
        "treated_columns": treated,
        "control_columns": control,
        "donors": [f"donor{index}" for index in range(donors)],
        "ages": [50.0 + index for index in range(donors)],
    }


def test_an_inverted_clock_blocks_rather_than_returning_a_reversed_estimate() -> None:
    """A negative slope reverses the sign of the contrast, so there is no estimate to give."""
    spec = design()
    frame = profiles([*spec["treated_columns"], *spec["control_columns"]])  # type: ignore[list-item]
    result = assess_reprogramming_experiment(
        frame,
        clock=clock(),
        resolution=resolution(slope=-0.3),
        name="inverted",
        comparator_is_protocol_matched=True,
        **spec,  # type: ignore[arg-type]
    )
    assert not result.usable
    assert result.estimate is None
    assert any("reads backwards" in reason for reason in result.blocked_by)
    assert "no estimate" in result.verdict()


def test_profiles_that_are_not_beta_values_block() -> None:
    """The failure this module shipped with: confident numbers from non-methylation input."""
    spec = design()
    frame = profiles(
        [*spec["treated_columns"], *spec["control_columns"]],
        scale=1000.0,  # type: ignore[list-item]
    )
    result = assess_reprogramming_experiment(
        frame,
        clock=clock(),
        resolution=resolution(),
        name="intensities",
        comparator_is_protocol_matched=True,
        **spec,  # type: ignore[arg-type]
    )
    assert not result.usable
    assert any("not beta values" in reason for reason in result.blocked_by)


def test_too_few_donors_blocks_because_arrays_are_not_people() -> None:
    """Two donors is two donors however many arrays they contributed."""
    spec = design(donors=2)
    frame = profiles([*spec["treated_columns"], *spec["control_columns"]])  # type: ignore[list-item]
    result = assess_reprogramming_experiment(
        frame,
        clock=clock(),
        resolution=resolution(),
        name="two donors",
        comparator_is_protocol_matched=True,
        **spec,  # type: ignore[arg-type]
    )
    assert not result.usable
    assert any("arrays are not people" in reason for reason in result.blocked_by)


def test_an_unpaired_design_with_an_age_gap_blocks() -> None:
    """The in vivo failure: a comparison of ages wearing the signature of an effect."""
    spec = design()
    frame = profiles([*spec["treated_columns"], *spec["control_columns"]])  # type: ignore[list-item]
    result = assess_reprogramming_experiment(
        frame,
        clock=clock(),
        resolution=resolution(),
        name="unpaired",
        comparator_is_protocol_matched=True,
        control_ages=[20.0] * len(spec["ages"]),
        **spec,  # type: ignore[arg-type]
    )
    assert not result.usable
    assert any("comparison is of ages" in reason for reason in result.blocked_by)


def test_a_paired_design_declares_its_balance_guard_as_structural() -> None:
    """Checking age balance between the same person and themselves proves nothing."""
    spec = design()
    frame = profiles([*spec["treated_columns"], *spec["control_columns"]])  # type: ignore[list-item]
    result = assess_reprogramming_experiment(
        frame,
        clock=clock(),
        resolution=resolution(),
        name="paired",
        comparator_is_protocol_matched=True,
        **spec,  # type: ignore[arg-type]
    )
    assert result.balance is None
    assert any("by construction" in note for note in result.declared)


def test_an_untreated_comparator_is_declared_with_its_false_positive_rate() -> None:
    """The condition that makes an estimate conditional must travel with the estimate."""
    spec = design()
    frame = profiles([*spec["treated_columns"], *spec["control_columns"]])  # type: ignore[list-item]
    result = assess_reprogramming_experiment(
        frame,
        clock=clock(),
        resolution=resolution(),
        name="untreated comparator",
        comparator_is_protocol_matched=False,
        **spec,  # type: ignore[arg-type]
    )
    assert result.usable
    assert any("untreated comparator" in note for note in result.declared)
    assert "Conditional on" in result.verdict()


def test_a_clock_that_does_not_resolve_its_window_is_declared_not_blocked() -> None:
    """An unresolving forward clock still carries information; a backwards one does not."""
    spec = design()
    frame = profiles([*spec["treated_columns"], *spec["control_columns"]])  # type: ignore[list-item]
    result = assess_reprogramming_experiment(
        frame,
        clock=clock(),
        resolution=resolution(spread=1.0),
        name="coarse",
        comparator_is_protocol_matched=True,
        **spec,  # type: ignore[arg-type]
    )
    assert result.usable
    assert any("does not resolve" in note for note in result.declared)


def test_the_estimate_carries_an_attenuation_bracket_and_donor_clustering() -> None:
    """One donor's several arrays are one observation, and the gain is not ignored."""
    spec = design()
    frame = profiles([*spec["treated_columns"], *spec["control_columns"]])  # type: ignore[list-item]
    result = assess_reprogramming_experiment(
        frame,
        clock=clock(),
        resolution=resolution(slope=0.5),
        name="bracketed",
        comparator_is_protocol_matched=True,
        **spec,  # type: ignore[arg-type]
    )
    assert result.usable
    assert result.bracket is not None
    assert result.donors == 6
    # The far end is the over-corrected one, so it is further from zero.
    assert abs(result.bracket[1]) > abs(result.bracket[0])


def test_mismatched_input_lengths_are_refused_outright() -> None:
    """A misaligned design is a programming error, not a finding."""
    spec = design()
    frame = profiles([*spec["treated_columns"], *spec["control_columns"]])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="same length"):
        assess_reprogramming_experiment(
            frame,
            treated_columns=spec["treated_columns"],  # type: ignore[arg-type]
            control_columns=spec["control_columns"][:-1],  # type: ignore[index]
            donors=spec["donors"],
            ages=spec["ages"],  # type: ignore[arg-type]
            clock=clock(),
            resolution=resolution(),
            name="bad",
            comparator_is_protocol_matched=True,
        )


def _subspace_fixture() -> tuple[pd.DataFrame, IdentitySubspace, LinearClock, ClockResolution]:
    """A paired contrast whose movement lies mostly along one known direction."""
    cpgs = [f"cg{index:08d}" for index in range(60)]
    rng = np.random.default_rng(17)
    frame = pd.DataFrame(
        rng.uniform(0.35, 0.65, (len(cpgs), 12)),
        index=cpgs,
        columns=[f"c{index}" for index in range(12)],
    )
    direction = np.zeros(len(cpgs))
    direction[:20] = 0.12
    # Trajectory endpoints defining the identity direction.
    for index in (8, 9, 10, 11):
        frame.iloc[:, index] = frame.iloc[:, index - 4].to_numpy() + direction
    # Treated arms move along the same direction, so the subspace is relevant to them.
    for index in (0, 1, 2, 3):
        frame.iloc[:, index] = frame.iloc[:, index + 4].to_numpy() + direction * 0.8
    clock = LinearClock(
        name="toy",
        coefficients=tuple(
            (cpg, 0.02 if position < 20 else 0.005) for position, cpg in enumerate(cpgs)
        ),
        intercept=0.0,
        transform="identity",
    )
    resolution = ClockResolution(
        name="toy",
        samples=20,
        age_window=(40.0, 70.0),
        slope=1.0,
        slope_standard_error=0.1,
        held_out_error=4.0,
        bias=0.0,
        acceleration_sd=5.0,
        chronological_spread=12.0,
    )
    subspace = identity_subspace(
        frame,
        trajectories=[([f"c{i}"], [f"c{i + 4}"]) for i in (4, 5, 6, 7)],
        cpgs=cpgs,
        rank=1,
        name="toy subspace",
    )
    return frame, subspace, clock, resolution


def test_a_subspace_without_its_adjudicated_count_is_refused() -> None:
    """A rank taken on trust cannot be checked, so it is not accepted."""
    frame, subspace, clock, resolution = _subspace_fixture()
    result = assess_reprogramming_experiment(
        frame,
        treated_columns=["c0", "c1", "c2", "c3"],
        control_columns=["c4", "c5", "c6", "c7"],
        donors=["d1", "d2", "d3", "d4"],
        ages=[60.0, 62.0, 64.0, 66.0],
        clock=clock,
        resolution=resolution,
        name="no count",
        comparator_is_protocol_matched=True,
        subspace=subspace,
    )
    assert not result.usable
    assert any("adjudicated for" in reason for reason in result.blocked_by)


def test_a_rank_from_a_different_trajectory_count_is_refused() -> None:
    """Rank and trajectory set must be adjudicated together, and this checks it."""
    frame, subspace, clock, resolution = _subspace_fixture()
    result = assess_reprogramming_experiment(
        frame,
        treated_columns=["c0", "c1", "c2", "c3"],
        control_columns=["c4", "c5", "c6", "c7"],
        donors=["d1", "d2", "d3", "d4"],
        ages=[60.0, 62.0, 64.0, 66.0],
        clock=clock,
        resolution=resolution,
        name="stale rank",
        comparator_is_protocol_matched=True,
        subspace=subspace,
        subspace_adjudicated_for=15,
    )
    assert not result.usable
    assert any("adjudicated together" in reason for reason in result.blocked_by)


def test_omitting_the_subspace_is_declared_not_silently_allowed() -> None:
    """A raw contrast may be reported, but never as though identity were removed."""
    frame, _, clock, resolution = _subspace_fixture()
    result = assess_reprogramming_experiment(
        frame,
        treated_columns=["c0", "c1", "c2", "c3"],
        control_columns=["c4", "c5", "c6", "c7"],
        donors=["d1", "d2", "d3", "d4"],
        ages=[60.0, 62.0, 64.0, 66.0],
        clock=clock,
        resolution=resolution,
        name="no subspace",
        comparator_is_protocol_matched=True,
    )
    assert result.relevance is None
    assert any("no identity subspace" in note for note in result.declared)


def test_a_relevant_subspace_is_carried_on_the_result() -> None:
    """When the subspace does remove the movement, the share is reported with the estimate."""
    frame, subspace, clock, resolution = _subspace_fixture()
    result = assess_reprogramming_experiment(
        frame,
        treated_columns=["c0", "c1", "c2", "c3"],
        control_columns=["c4", "c5", "c6", "c7"],
        donors=["d1", "d2", "d3", "d4"],
        ages=[60.0, 62.0, 64.0, 66.0],
        clock=clock,
        resolution=resolution,
        name="relevant",
        comparator_is_protocol_matched=True,
        subspace=subspace,
        subspace_adjudicated_for=4,
    )
    assert result.relevance is not None
    assert result.relevance.identity_share > 0.5
    assert result.relevance.relevant


def test_an_age_gap_between_arms_is_reported() -> None:
    """The 4F imbalance: treated start at 1.75, controls reach down to 0.25."""
    treated = [1.75, 1.94, 2.10, 2.24, 1.80]
    control = [0.25, 0.50, 1.54, 1.90, 2.20]
    balance = check_arm_balance(treated, control, name="4F")
    assert not balance.balanced
    assert balance.treated_floor == pytest.approx(1.75)
    assert balance.unmatched_fraction == pytest.approx(0.6)
    message = balance.verdict()
    assert "A clock reads age" in message
    assert "overlapping" in message

    # Restricting the comparator to the overlapping range fixes it.
    matched = check_arm_balance(treated, [1.90, 2.20, 1.80, 2.05, 1.95], name="4F")
    assert matched.balanced
    assert "age-matched" in matched.verdict()


def test_a_balance_check_needs_finite_ages_in_both_arms() -> None:
    """Two ages per arm, all finite, or there is nothing to compare."""
    with pytest.raises(ValueError, match="at least two ages"):
        check_arm_balance([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="must all be finite"):
        check_arm_balance([1.0, float("nan")], [1.0, 2.0])


def test_measurements_are_not_counted_as_subjects() -> None:
    """168 arrays from 30 animals are not 168 independent units."""
    animals = [f"mouse{index}" for index in range(30)]
    with pytest.raises(ValueError, match="only 30 subjects"):
        assert_one_row_per_subject(animals, measurements=168, name="4F in vivo")
    # One value per animal is fine.
    assert_one_row_per_subject(animals, measurements=30)


def test_the_inflation_factor_is_named_in_the_refusal() -> None:
    """The refusal says how far precision was overstated, not merely that it was."""
    animals = [f"m{index}" for index in range(4)]
    with pytest.raises(ValueError, match=r"4\.0x"):
        assert_one_row_per_subject(animals, measurements=64)


def _in_vivo_fixture(
    *, tissues: int = 6, treated_count: int = 5, control_count: int = 5, effect: float = 0.0
) -> tuple[dict[str, float], dict[str, str], dict[str, float], list[str]]:
    """Animals contributing several tissues each, with age-matched arms by default."""
    rng = np.random.default_rng(11)
    readings, animals, ages, treated = {}, {}, {}, []
    for index in range(treated_count + control_count):
        animal = f"m{index}"
        is_treated = index < treated_count
        ages[animal] = 2.0 + float(rng.uniform(-0.05, 0.05))
        if is_treated:
            treated.append(animal)
        offset = float(rng.normal(0.0, 0.2)) + (effect if is_treated else 0.0)
        for tissue in range(tissues):
            array = f"{animal}_t{tissue}"
            readings[array] = ages[animal] + offset + float(rng.normal(0.0, 0.05))
            animals[array] = animal
    return readings, animals, ages, treated


def test_the_in_vivo_entry_point_counts_animals_not_arrays() -> None:
    """Thirty arrays from ten animals are ten units, and the verdict says so."""
    readings, animals, ages, treated = _in_vivo_fixture()
    result = assess_in_vivo_experiment(
        readings,
        animals=animals,
        ages=ages,
        treated=treated,
        name="4F",
        calibration_source="in-experiment slopes",
    )
    assert result.usable
    assert result.arrays == 60
    assert result.animals == 10
    assert result.treated_animals == 5
    assert abs(result.estimate) < 0.5
    message = result.verdict()
    assert "60 arrays" in message
    assert "in-experiment slopes" in message
    assert "nine times in ten" in message


def test_an_age_imbalanced_comparator_is_restricted_not_used() -> None:
    """Controls below the treated floor are cut, as matching took +0.440 y to +0.002."""
    readings, animals, ages, treated = _in_vivo_fixture()
    for index in (5, 6):  # two young controls with no treated counterpart
        ages[f"m{index}"] = 0.3
    result = assess_in_vivo_experiment(
        readings, animals=animals, ages=ages, treated=treated, name="4F"
    )
    assert result.comparator_restricted
    assert result.control_animals == 3
    assert result.balance.balanced


def test_too_few_matched_controls_blocks_rather_than_guesses() -> None:
    """When matching leaves one control, the answer is a refusal, not an estimate."""
    readings, animals, ages, treated = _in_vivo_fixture()
    for index in (5, 6, 7, 8):
        ages[f"m{index}"] = 0.3
    result = assess_in_vivo_experiment(
        readings, animals=animals, ages=ages, treated=treated, name="4F"
    )
    assert not result.usable
    assert any("too few to compare" in reason for reason in result.blocked)
    assert "blocked" in result.verdict()


def test_the_detectable_effect_is_reported_so_a_null_is_not_absence() -> None:
    """A null must come with the smallest effect the design could have caught."""
    readings, animals, ages, treated = _in_vivo_fixture()
    result = assess_in_vivo_experiment(
        readings, animals=animals, ages=ages, treated=treated, name="4F"
    )
    assert result.excluded_above(0.9) > result.standard_error
    assert result.excluded_above(0.99) > result.excluded_above(0.8)
    with pytest.raises(ValueError, match="power must lie"):
        result.excluded_above(0.4)


def test_an_animal_without_an_age_cannot_be_balance_checked() -> None:
    """Every animal needs an age, since the arms must be checked for balance."""
    readings, animals, ages, treated = _in_vivo_fixture()
    del ages["m7"]
    with pytest.raises(ValueError, match="no age"):
        assess_in_vivo_experiment(readings, animals=animals, ages=ages, treated=treated, name="4F")
