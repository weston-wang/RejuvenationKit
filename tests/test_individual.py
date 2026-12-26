"""One dog's numbers: start age, breed, biological age, conditions, exposure, sex."""

from __future__ import annotations

import pytest

from rejuvenatekit.synergy.individual import (
    REFERENCE_START_FRACTION,
    Dog,
    Gompertz,
    IndividualFactors,
    cancer_hazard_multiplier_for_share,
    cause_weight,
    exposure_multiplier,
    individual_risks,
    lifespan_percent_from_cancer_change,
    start_age_band,
)
from rejuvenatekit.synergy.toxicity import load_toxicity

FACTORS = IndividualFactors.load()


def test_the_mortality_curve_reproduces_the_median_it_was_built_from() -> None:
    """Half the dogs must reach the median, or every number downstream is on a wrong curve."""
    curve = Gompertz(14.0)
    assert curve.age_at_mortality(0.5) == pytest.approx(14.0, abs=0.05)
    # A dog already alive at 10 outlives the population median: survivor selection, not a bug.
    assert curve.age_at_mortality(0.5, start=10.0) > 14.0


def test_the_two_structures_agree_at_the_reference_age_and_part_later() -> None:
    """The band is narrow where the trials are and widens for a dog that starts late."""
    reference = REFERENCE_START_FRACTION * 14.0
    at_reference = start_age_band(13.1, reference, 14.0)
    late = start_age_band(13.1, 12.0, 14.0)
    assert at_reference.rate_months == pytest.approx(at_reference.level_months, rel=0.05)
    low, high = late.months
    assert high > 2 * low
    # Slowing the rate must pay less the later it starts; cutting the level need not.
    assert late.rate_months < at_reference.rate_months


def test_a_later_start_is_never_worth_more_in_months_under_rate_slowing() -> None:
    """Monotone by construction: less climb left to slow."""
    months = [start_age_band(13.1, age, 14.0).rate_months for age in (4, 6, 8, 10, 12)]
    assert months == sorted(months, reverse=True)


def test_an_mtor_agent_is_worth_more_to_a_breed_that_dies_of_cancer() -> None:
    """Credit an agent for the causes this dog will actually die of."""
    effects = {"MTORC1": -0.6, "IGF1": -0.4}
    big = Dog(weight_kg=30.0, breed_median_years=11.0, age_years=6.0)
    small = Dog(weight_kg=5.0, breed_median_years=15.0, age_years=6.0)
    assert cause_weight(effects, big, FACTORS) > 1.0
    assert cause_weight(effects, small, FACTORS) < 1.0
    # An agent acting on the kidney goes the other way.
    renal = {"KIDNEY_PHOSPHATE_LOAD": 0.8}
    assert cause_weight(renal, big, FACTORS) < cause_weight(renal, small, FACTORS)


def test_exposure_only_moves_for_agents_the_transporter_handles() -> None:
    """An MDR1 deletion does nothing to a mineral and triples a P-glycoprotein substrate."""
    affected = Dog(weight_kg=20.0, breed_median_years=12.0, age_years=8.0, mdr1="affected")
    assert exposure_multiplier("142-rapamycin", affected, FACTORS) == pytest.approx(3.0)
    assert exposure_multiplier("028-vitamin-d3", affected, FACTORS) == pytest.approx(1.0)
    both = Dog(
        weight_kg=20.0,
        breed_median_years=12.0,
        age_years=8.0,
        mdr1="carrier",
        cyp3a_inhibitor_co_medication="strong",
        sex="female",
    )
    assert exposure_multiplier("142-rapamycin", both, FACTORS) == pytest.approx(1.7 * 4.0 * 1.15)


def test_more_exposure_narrows_the_margin_in_proportion() -> None:
    """Three times the blood level is three times the dose, so a third of the margin."""
    rapamycin = load_toxicity()["142-rapamycin"]
    plain = Dog(weight_kg=20.0, breed_median_years=12.0, age_years=8.0)
    affected = Dog(weight_kg=20.0, breed_median_years=12.0, age_years=8.0, mdr1="affected")
    before = individual_risks(rapamycin, "142-rapamycin", plain, FACTORS)
    after = individual_risks(rapamycin, "142-rapamycin", affected, FACTORS)
    assert after["GI_MUCOSAL_INJURY"].margin_of_exposure == pytest.approx(
        before["GI_MUCOSAL_INJURY"].margin_of_exposure / 3.0, rel=1e-6
    )
    assert after["GI_MUCOSAL_INJURY"].probability > before["GI_MUCOSAL_INJURY"].probability


def test_a_condition_spends_reserve_at_its_own_organ_only() -> None:
    """Kidney disease must not make the gut lining look riskier."""
    rapamycin = load_toxicity()["142-rapamycin"]
    plain = Dog(weight_kg=20.0, breed_median_years=12.0, age_years=8.0)
    sick = Dog(
        weight_kg=20.0,
        breed_median_years=12.0,
        age_years=8.0,
        conditions=("chronic_kidney_disease",),
    )
    before = individual_risks(rapamycin, "142-rapamycin", plain, FACTORS)
    after = individual_risks(rapamycin, "142-rapamycin", sick, FACTORS)
    assert after["GI_MUCOSAL_INJURY"].margin_of_exposure == pytest.approx(
        before["GI_MUCOSAL_INJURY"].margin_of_exposure
    )
    assert "chronic_kidney_disease" in FACTORS.condition_organ_reserve


def test_biological_age_displaces_the_birthday() -> None:
    """Where the dog sits on the curve is what the start-age model uses."""
    old_for_its_age = Dog(
        weight_kg=20.0, breed_median_years=12.0, age_years=8.0, biological_age_years=11.0
    )
    assert old_for_its_age.effective_age == 11.0
    by_biology = start_age_band(13.1, old_for_its_age.effective_age, 12.0)
    by_birthday = start_age_band(13.1, old_for_its_age.age_years, 12.0)
    assert by_biology.rate_months < by_birthday.rate_months


def test_a_weekly_dose_is_judged_by_time_above_the_threshold_too() -> None:
    """A threshold organ cares how long it is over the line, not about the weekly average."""
    from rejuvenatekit.synergy.individual import time_above_threshold_margin

    # Below the threshold at every point of the week: no time above it at all.
    assert time_above_threshold_margin(9.35, 1.0, 168.0, 38.7) == float("inf")
    # The share above grows with the logarithm of the exposure, so the margin falls fast
    # once the peak crosses the line.
    tripled = time_above_threshold_margin(9.35, 3.0, 168.0, 38.7)
    sextupled = time_above_threshold_margin(9.35, 6.0, 168.0, 38.7)
    assert sextupled < tripled
    # A shorter half-life spends less of the week up there, so the margin is wider.
    assert time_above_threshold_margin(9.35, 6.0, 168.0, 12.0) > sextupled


def test_the_stricter_of_the_two_exposure_metrics_is_the_one_used() -> None:
    """Choosing a metric must never be able to make an agent look safer."""
    rapamycin = load_toxicity()["142-rapamycin"]
    dog = Dog(
        weight_kg=20.0,
        breed_median_years=12.0,
        age_years=8.0,
        mdr1="affected",
        cyp3a_inhibitor_co_medication="moderate",
    )
    risks = individual_risks(rapamycin, "142-rapamycin", dog, FACTORS)
    plain = individual_risks(
        rapamycin,
        "142-rapamycin",
        Dog(weight_kg=20.0, breed_median_years=12.0, age_years=8.0),
        FACTORS,
    )
    assert (
        risks["GI_MUCOSAL_INJURY"].margin_of_exposure
        < plain["GI_MUCOSAL_INJURY"].margin_of_exposure
    )


def test_the_non_cancer_hazard_rises_with_age_and_with_adult_weight() -> None:
    """The piece the cancer model asks for: everything except neoplasia, per dog-year."""
    from rejuvenatekit.synergy.individual import non_cancer_hazard

    assert non_cancer_hazard(10.0, 20.0) > non_cancer_hazard(5.0, 20.0)
    assert non_cancer_hazard(8.0, 45.0) > non_cancer_hazard(8.0, 20.0)
    assert 0.0 < non_cancer_hazard(8.0, 20.0) < 2.0


def test_cancer_and_everything_else_are_allowed_different_age_shapes() -> None:
    """One curve times a fixed share forces a shape the two causes do not share."""
    from rejuvenatekit.synergy.individual import CANCER_HAZARD_RATE, TwoComponentMortality

    split = TwoComponentMortality.for_breed(11.7, 0.38)
    assert split.age_at_mortality(0.5) == pytest.approx(11.7, abs=0.05)
    assert split.cancer_share() == pytest.approx(0.38, abs=0.01)
    # The measured cancer rate is steeper than what is left over, which is the whole point.
    assert split.cancer_rate == pytest.approx(CANCER_HAZARD_RATE)
    assert split.other_rate < split.cancer_rate


def test_a_breed_that_dies_of_cancer_more_gets_a_bigger_cancer_component() -> None:
    """The split has to answer to the share it was given, not just to the median."""
    from rejuvenatekit.synergy.individual import TwoComponentMortality

    toy = TwoComponentMortality.for_breed(12.9, 0.11)
    giant = TwoComponentMortality.for_breed(9.7, 0.53)
    assert giant.cancer_level > toy.cancer_level
    assert giant.cancer_share() > toy.cancer_share()


def test_the_cancer_share_turns_over_at_the_giant_end() -> None:
    """Giant breeds die of cancer less often than large ones, not more.

    Great Dane 13%, Newfoundland 14%, St Bernard 19%, Irish Wolfhound 22%: the monotone
    rise this file used to carry generalised the Bernese Mountain Dog, which is an outlier
    even against the body-mass fit.
    """
    shares = FACTORS.cause_shares_by_size
    assert shares["giant"]["neoplasia"] < shares["large"]["neoplasia"]
    assert shares["giant"]["neoplasia"] < shares["medium"]["neoplasia"]
    effects = {"MTORC1": -0.6, "IGF1": -0.4}
    large = Dog(weight_kg=30.0, breed_median_years=11.0, age_years=6.0)
    giant = Dog(weight_kg=55.0, breed_median_years=9.0, age_years=6.0)
    assert cause_weight(effects, giant, FACTORS) < cause_weight(effects, large, FACTORS)


def test_the_toy_breed_cancer_share_stays_near_the_per_breed_data() -> None:
    """Per-breed neoplastic fractions at 5 kg run 4% to 11%, not a quarter of deaths."""
    shares = FACTORS.cause_shares_by_size
    assert shares["toy"]["neoplasia"] < 0.15
    assert shares["toy"]["neoplasia"] < shares["small"]["neoplasia"] < shares["medium"]["neoplasia"]
    for block in shares.values():
        assert sum(block.values()) == pytest.approx(1.0)


def test_a_change_in_cancer_share_understates_the_change_in_hazard() -> None:
    """Competing risks: a dog spared a tumour still dies of something else."""
    multiplier = cancer_hazard_multiplier_for_share(10.9, 0.3271, 0.2851)
    # The share fell by 12.8% relative; the hazard behind it fell by more than that.
    assert 0.70 < multiplier < 0.85
    assert (1.0 - multiplier) > (0.3271 - 0.2851) / 0.3271


def test_cutting_cancer_buys_less_life_than_people_expect() -> None:
    """The cancer hazard doubles every 1.73 years, so holding it down shifts little."""
    modest = lifespan_percent_from_cancer_change(10.9, 0.3271, 0.2851)
    assert 1.0 < modest < 2.5
    halved = lifespan_percent_from_cancer_change(10.9, 0.3271, 0.3271 / 2)
    assert halved < 8.0
    assert halved > modest
    # A small dog, whose deaths are less often neoplastic, gains less from the same change.
    small = lifespan_percent_from_cancer_change(12.9, 0.20, 0.20 * 0.87)
    assert small < modest
