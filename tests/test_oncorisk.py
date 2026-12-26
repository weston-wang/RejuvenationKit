"""Tests for the cancer-risk layer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rejuvenatekit.synergy import oncorisk as o

KNOWLEDGE = Path(o.__file__).parent / "knowledge"


def _dog() -> o.DogProfile:
    return o.DogProfile(weight_kg=30.0, age_years=10.0)


def test_baseline_reproduces_published_lifetime_cancer_share() -> None:
    """The fitted baseline must hit Nunney's size relation across the whole size range."""
    for weight in (5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 70.0):
        dog = o.DogProfile(weight_kg=weight, age_years=8.0)
        probability, median = o.lifetime_cancer_risk(dog)
        assert probability == pytest.approx(dog.nunney_cancer_share, abs=0.01)
        assert median == pytest.approx(dog.expected_lifespan_years, abs=0.15)


def test_initiated_cell_supply_scales_with_body_weight() -> None:
    """Nunney's within-species cell-number scaling should fall out of the fit, not be imposed.

    The supply is fitted per dog against the lifetime cancer share and never told about body
    weight directly, so its scaling is an independent check on the linear cell-number
    relation. A giant breed should need roughly an order of magnitude more than a toy.
    """
    toy, _ = o.baseline_params(o.DogProfile(weight_kg=5.0, age_years=8.0))
    giant, _ = o.baseline_params(o.DogProfile(weight_kg=60.0, age_years=8.0))
    ratio = giant.nu_per_year / toy.nu_per_year
    assert 6.0 < ratio < 40.0


def test_noncancer_slope_steepens_in_giant_breeds() -> None:
    """The size dependence is the point of taking this rate from the individual-dog model."""
    assert o.noncancer_slope(60.0) > o.noncancer_slope(30.0)
    assert o.noncancer_slope(5.0) > o.noncancer_slope(20.0)
    assert o.noncancer_slope(1.0) == pytest.approx(o.noncancer_slope(5.0))
    assert o.noncancer_slope(200.0) == pytest.approx(o.noncancer_slope(60.0))


def test_lifetime_cancer_share_peaks_at_intermediate_size() -> None:
    """Giant breeds die of cancer less often because competing mortality truncates them."""
    shares = {
        weight: o.lifetime_cancer_risk(o.DogProfile(weight_kg=weight, age_years=8.0))[0]
        for weight in (5.0, 33.0, 70.0)
    }
    assert shares[33.0] > shares[5.0]
    assert shares[33.0] > shares[70.0]


def test_fitted_hazard_slope_matches_agria() -> None:
    """The cancer hazard must double about every 1.7 years between ages 5 and 10."""
    dog = _dog()
    params, _level = o.baseline_params(dog)
    ages, hazard = o.hazard_curve(params, horizon_years=dog.horizon)
    window = (ages >= 5.0) & (ages <= 10.0)
    slope = float(np.polyfit(ages[window], np.log(np.clip(hazard[window], 1e-300, None)), 1)[0])
    assert slope == pytest.approx(o.AGRIA_CANCER_LOG_SLOPE, rel=0.02)
    assert float(np.log(2) / slope) == pytest.approx(1.73, abs=0.05)


def test_hazard_is_monotone_and_finite() -> None:
    params = o.CarcinogenesisParams(nu_per_year=1e-4, lam_per_year=3.0)
    ages, hazard = o.hazard_curve(params, horizon_years=15.0)
    assert np.all(np.isfinite(hazard))
    assert np.all(np.diff(hazard[1:]) >= -1e-12)
    assert ages[-1] == pytest.approx(15.0)


def test_weekly_dosing_suppresses_lymphocytes_far_less_than_daily() -> None:
    """The whole schedule argument: mTORC1 engagement is cheap, immune suppression is not."""
    weekly = o.rapamycin_exposure("enteric_patent", interval_h=168.0)
    daily = o.rapamycin_exposure("enteric_patent", interval_h=24.0)
    assert weekly.lymphocyte_suppression < 0.25
    assert daily.lymphocyte_suppression > 0.6
    assert daily.mtorc1_engagement > weekly.mtorc1_engagement
    # Ratio of immune cost is larger than the ratio of target engagement.
    assert (
        daily.lymphocyte_suppression / weekly.lymphocyte_suppression
        > daily.mtorc1_engagement / weekly.mtorc1_engagement
    )


def test_lymphocyte_suppression_rises_with_dose_frequency_and_exposure() -> None:
    previous = -1.0
    for interval in (168.0, 72.0, 48.0, 24.0):
        exposure = o.rapamycin_exposure("enteric_patent", interval_h=interval)
        assert exposure.lymphocyte_suppression > previous
        previous = exposure.lymphocyte_suppression
    low = o.rapamycin_exposure("enteric_patent", exposure_multiplier=1.0)
    high = o.rapamycin_exposure("enteric_patent", exposure_multiplier=4.0)
    assert high.lymphocyte_suppression > low.lymphocyte_suppression


def test_immune_effect_is_biphasic() -> None:
    """Gain at low sustained suppression, loss at high: the Mannick inverted U."""
    gentle = o.ExposureProfile(
        mtorc1_engagement=0.6, lymphocyte_suppression=0.02, peak_ng_ml=2.0, trough_ng_ml=0.0
    )
    heavy = o.ExposureProfile(
        mtorc1_engagement=1.0, lymphocyte_suppression=0.95, peak_ng_ml=20.0, trough_ng_ml=15.0
    )
    assert o.immune_clearance_effect(gentle) > 0.0
    assert o.immune_clearance_effect(heavy) < 0.0


def test_calibration_reproduces_the_transplant_hazard_ratio() -> None:
    """The one free coefficient must put the reference regimen back on its anchor."""
    dog = o.DogProfile(weight_kg=30.0, age_years=8.0)
    coefficient = o.calibrate_mtor_promotion(dog=dog, attribution=1.0)
    reference = o.weekly_exposure_profile(
        cmax_ng_ml=o.TRANSPLANT_REFERENCE["cmax_ng_ml"],
        half_life_h=o.TRANSPLANT_REFERENCE["half_life_h"],
        interval_h=o.TRANSPLANT_REFERENCE["interval_h"],
    )
    effects = {
        "promotion": coefficient * reference.mtorc1_engagement,
        "clearance": o.immune_clearance_effect(reference) + 0.05 * reference.mtorc1_engagement,
    }
    assert o.hazard_ratio(dog, effects) == pytest.approx(o.KNOLL_MALIGNANCY_HR, abs=0.02)


def test_calibration_absorbs_most_of_the_leverage_assumption() -> None:
    """Calibrating at each division rate keeps the sign robust even as magnitude moves."""
    dog = _dog()
    exposure = o.rapamycin_exposure("enteric_patent")
    changes = []
    for lam in (1.0, 3.0, 10.0, 30.0):
        coefficient = o.calibrate_mtor_promotion(lam_per_year=lam)
        effect = o.AgentOncoEffect(
            agent_id="142-rapamycin",
            promotion=coefficient * exposure.mtorc1_engagement,
            clearance=0.05 * exposure.mtorc1_engagement,
        )
        result = o.cancer_risk(
            dog, effect, exposure=exposure, lam_per_year=lam, immune_channel=True
        )
        changes.append(result.relative_change_pct)
    assert all(change < 0 for change in changes)


def test_weekly_rapamycin_is_protective_under_both_pharmacokinetics() -> None:
    dog = _dog()
    for scenario in o.RAPAMYCIN_PK:
        exposure = o.rapamycin_exposure(scenario)
        coefficient = o.calibrate_mtor_promotion()
        effect = o.AgentOncoEffect(
            agent_id="142-rapamycin",
            promotion=coefficient * exposure.mtorc1_engagement,
            clearance=0.05 * exposure.mtorc1_engagement,
        )
        result = o.cancer_risk(dog, effect, exposure=exposure, immune_channel=True)
        assert result.direction == "protective"


def test_starting_earlier_helps_more() -> None:
    """Promotion effects act on clones that exist, so later starts buy less."""
    exposure = o.rapamycin_exposure("enteric_patent")
    coefficient = o.calibrate_mtor_promotion()
    effect = o.AgentOncoEffect(
        agent_id="142-rapamycin",
        promotion=coefficient * exposure.mtorc1_engagement,
        clearance=0.05 * exposure.mtorc1_engagement,
    )
    changes = [
        o.cancer_risk(
            o.DogProfile(weight_kg=30.0, age_years=age),
            effect,
            exposure=exposure,
            immune_channel=True,
        ).relative_change_pct
        for age in (7.0, 10.0, 13.0)
    ]
    assert changes[0] < changes[1] < changes[2]


def test_biological_age_moves_the_answer() -> None:
    exposure = o.rapamycin_exposure("enteric_patent")
    effect = o.AgentOncoEffect(
        agent_id="142-rapamycin",
        promotion=o.calibrate_mtor_promotion() * exposure.mtorc1_engagement,
    )
    young = o.cancer_risk(
        o.DogProfile(weight_kg=30.0, age_years=10.0, biological_age_offset_years=-2.0),
        effect,
        exposure=exposure,
        immune_channel=True,
    )
    old = o.cancer_risk(
        o.DogProfile(weight_kg=30.0, age_years=10.0, biological_age_offset_years=2.0),
        effect,
        exposure=exposure,
        immune_channel=True,
    )
    assert young.relative_change_pct < old.relative_change_pct


def test_breed_excess_raises_the_baseline_share() -> None:
    plain = o.lifetime_cancer_risk(o.DogProfile(weight_kg=30.0, age_years=10.0))[0]
    bernese = o.lifetime_cancer_risk(
        o.DogProfile(weight_kg=30.0, age_years=10.0, breed_cancer_mrr=1.65)
    )[0]
    assert bernese > plain * 1.3


def test_exposure_multiplier_raises_the_immune_cost() -> None:
    """An MDR1 variant or a CYP3A inhibitor pushes a weekly dose toward the daily regime."""
    typical = o.rapamycin_exposure("immediate_release", exposure_multiplier=1.0)
    variant = o.rapamycin_exposure("immediate_release", exposure_multiplier=4.0)
    assert o.immune_clearance_effect(variant) < o.immune_clearance_effect(typical)


def test_comorbidity_raises_promotion_and_immune_weight() -> None:
    plain = o.DogProfile(weight_kg=30.0, age_years=8.0)
    diabetic = o.DogProfile(weight_kg=30.0, age_years=8.0, conditions=frozenset({"diabetes"}))
    infected = o.DogProfile(
        weight_kg=30.0, age_years=8.0, conditions=frozenset({"chronic_infection"})
    )
    assert diabetic.promotion_comorbidity_effect() > plain.promotion_comorbidity_effect()
    assert infected.immune_clearance_weight() > plain.immune_clearance_weight()


def test_antioxidants_are_not_scored_as_monotonically_protective() -> None:
    """The channel split must reproduce the Sayin and SELECT direction, not reverse it."""
    curated = o.load_onco_knowledge()["agents"]
    for agent_id in ("022-n-acetylcysteine", "031-vitamin-e"):
        channels = curated[agent_id]["channels"]  # type: ignore[index]
        assert channels["initiation"] < 0.0
        assert channels["promotion"] > 0.0
        assert channels["clearance"] < 0.0
    result = o.cancer_risk(_dog(), o.derive_effects({}, curated=curated)["022-n-acetylcysteine"])
    assert result.direction == "harmful"


def test_curated_entries_carry_a_basis_and_notes() -> None:
    data = json.loads((KNOWLEDGE / "oncogenic_channels.json").read_text(encoding="utf-8"))
    for agent_id, entry in data["agents"].items():
        assert entry["basis"] in {"curated", "inferred", "calibrated"}, agent_id
        assert entry["notes"], agent_id
        assert set(entry["channels"]) == set(o.CHANNELS), agent_id


def test_derive_effects_covers_every_annotated_agent() -> None:
    annotations = json.loads((KNOWLEDGE / "agent_annotations.json").read_text(encoding="utf-8"))[
        "agents"
    ]
    curated = o.load_onco_knowledge()["agents"]
    effects = o.derive_effects(annotations, curated=curated)  # type: ignore[arg-type]
    assert set(annotations) <= set(effects)
    assert any(effect.basis != "derived" for effect in effects.values())


def test_derived_effects_are_bounded() -> None:
    """Annotation breadth must not buy an unbounded effect."""
    targets = [{"node": "MTORC1", "sign": 1, "confidence": 1.0} for _ in range(50)]
    effects = o.channel_effects_from_targets(targets)
    assert abs(effects["promotion"]) <= 0.125


def test_harm_probability_is_near_zero_for_the_trial_regimen() -> None:
    result = o.harm_probability(_dog(), scenario="enteric_patent", draws=40)
    assert result["p_harmful"] < 0.05
    assert result["median_relative_pct"] < 0.0


def test_profile_validation() -> None:
    with pytest.raises(ValueError):
        o.DogProfile(weight_kg=0.0, age_years=8.0)
    with pytest.raises(ValueError):
        o.DogProfile(weight_kg=30.0, age_years=-1.0)
    with pytest.raises(ValueError):
        o.DogProfile(weight_kg=30.0, age_years=8.0, exposure_multiplier=0.0)
    with pytest.raises(ValueError):
        o.CarcinogenesisParams(nu_per_year=1e-6, lam_per_year=0.1, net_growth_per_year=0.4)


def test_cancer_benefit_does_not_translate_into_much_median_lifespan() -> None:
    """A large cut in cancer risk buys little median life, and less the later it starts.

    Worth a test because it is the easiest result here to overstate. The cancer hazard
    doubles every 1.73 years, so a hazard multiplier shifts the cancer curve by only
    ``ln(multiplier)`` over that rate, and the competing hazard closes most of the gap.
    """
    exposure = o.rapamycin_exposure("enteric_patent")
    effect = o.AgentOncoEffect(
        agent_id="142-rapamycin",
        promotion=o.calibrate_mtor_promotion() * exposure.mtorc1_engagement,
        clearance=0.05 * exposure.mtorc1_engagement,
    )
    early = o.cancer_risk(
        o.DogProfile(weight_kg=30.0, age_years=7.0),
        effect,
        exposure=exposure,
        immune_channel=True,
    )
    late = o.cancer_risk(
        o.DogProfile(weight_kg=30.0, age_years=10.0),
        effect,
        exposure=exposure,
        immune_channel=True,
    )
    # Both cut cancer risk substantially.
    assert early.relative_change_pct < -15.0
    assert late.relative_change_pct < -15.0
    # Neither buys much median life, and the later start buys far less.
    assert 0.0 < late.median_lifespan_gain_months < 2.0
    assert late.median_lifespan_gain_months < early.median_lifespan_gain_months
    assert early.median_lifespan_gain_months < 12.0


def test_hazard_ratio_is_stronger_than_the_share_change() -> None:
    """Competing risks mean a share change understates the hazard change behind it."""
    dog = _dog()
    exposure = o.rapamycin_exposure("enteric_patent")
    effect = o.AgentOncoEffect(
        agent_id="142-rapamycin",
        promotion=o.calibrate_mtor_promotion() * exposure.mtorc1_engagement,
        clearance=0.05 * exposure.mtorc1_engagement,
    )
    result = o.cancer_risk(dog, effect, exposure=exposure, immune_channel=True)
    ratio = o.hazard_ratio(dog, result.effects, window_years=5.0)
    share_ratio = result.treated_cancer_death_pct / result.baseline_cancer_death_pct
    assert ratio < share_ratio


def test_dose_response_fit_reproduces_the_two_measured_vitamin_e_points() -> None:
    """The two-point fit must return the serum alpha-tocopherol rises it was fitted through."""
    half, maximum = o.fit_half_saturating(50.0, 0.60, 400.0, 1.39)
    assert half == pytest.approx(92.67, abs=0.05)
    assert maximum * 50.0 / (50.0 + half) == pytest.approx(0.60, abs=1e-6)
    assert maximum * 400.0 / (400.0 + half) == pytest.approx(1.39, abs=1e-6)


def test_dose_response_saturates_rather_than_scaling_in_proportion() -> None:
    """A fifth of the studied dose must keep far more than a fifth of the effect.

    This is the whole point of the saturating shape, and it is what Kashif 2023 measured: a
    ten-fold dose range gave the same rise in metastasis. If this test ever reads close to
    0.2 then the curve has become proportional and the dose layer is telling owners they can
    dose their way out of the antioxidant result, which the evidence does not support.
    """
    response = o.DOSE_RESPONSES["031-vitamin-e"]
    fifth = response.scale(response.anchor_dose_mg_per_kg_day / 5.0)
    assert 0.5 < fifth < 0.8
    assert response.scale(response.anchor_dose_mg_per_kg_day) == pytest.approx(1.0)
    # Far above the studied dose the effect must not run away.
    assert response.scale(response.anchor_dose_mg_per_kg_day * 100.0) < 1.3


def test_omega3_is_not_scored_as_an_antioxidant() -> None:
    """Omega-3 must not carry a negative clearance term, and must turn at the measured dose.

    EPA and DHA donate no electron and scavenge nothing, so the antioxidant penalty does not
    apply to them. Above the dose at which Guillot 2009 measured peroxidation rising, the
    clearance term must be positive, and the routine canine dose is above it.
    """
    reversal = o.OMEGA3_PEROXIDATION_REVERSAL_MG_PER_KG_DAY
    assert o.omega3_channels(reversal)["clearance"] == pytest.approx(0.0, abs=1e-9)
    assert o.omega3_channels(reversal / 4.0)["clearance"] < 0.0
    assert o.omega3_channels(reversal * 4.0)["clearance"] > 0.0
    # The canine label dose, 50-110 mg EPA+DHA/kg/day, sits on the pro-oxidant side.
    for dose in (50.0, 110.0):
        assert o.omega3_channels(dose)["clearance"] > 0.0


def test_stacked_glutathione_precursors_are_put_on_one_basis() -> None:
    """Three precursors of one pool must add as cysteine, not as labelled milligrams."""
    alone = o.cysteine_equivalents_mg(n_acetylcysteine_mg=100.0)
    stacked = o.cysteine_equivalents_mg(
        n_acetylcysteine_mg=100.0, methionine_mg=100.0, glutathione_mg=50.0
    )
    assert stacked > alone
    # Adding labels would have given 250 mg; the shared pool gives far less.
    assert stacked < 0.5 * 250.0
    assert o.nac_equivalent_mg(alone) == pytest.approx(100.0, abs=0.5)


def test_intermittent_dosing_helps_a_short_lived_biomarker_far_more() -> None:
    """Spacing doses out must help the pulse and barely touch the persistent one.

    Vitamin E rides on lipoproteins with a 57 h half-life, so a twice-weekly schedule holds a
    nearly flat level and keeps most of its effect. The glutathione rise after
    N-acetylcysteine is a pulse of a few hours, so the same schedule is close to
    proportional. A product is not one exposure just because it is one chew.
    """
    twice_weekly = 84.0
    vitamin_e = o.schedule_scale(
        "031-vitamin-e",
        interval_h=twice_weekly,
        dose_response=o.DOSE_RESPONSES["031-vitamin-e"],
        dose_mg_per_kg_day=2.78,
    )
    cysteine = o.schedule_scale(
        "022-n-acetylcysteine",
        interval_h=twice_weekly,
        dose_response=o.DOSE_RESPONSES["022-n-acetylcysteine"],
        dose_mg_per_kg_day=12.4,
    )
    proportional = 24.0 / twice_weekly
    assert cysteine == pytest.approx(proportional, abs=0.05)
    assert vitamin_e > 2.0 * cysteine
    assert o.schedule_scale("031-vitamin-e", interval_h=24.0) == pytest.approx(1.0)


def test_a_nutrient_dose_inside_the_requirement_is_not_charged_as_an_excess() -> None:
    """Selenium at or under what the diet already supplies must score small.

    Scoring a labelled microgram count against a trial dose that was itself pure excess over
    a replete diet double-counts the diet, which is the same error the harm model made before
    it carried a baseline load.
    """
    label = 20.0 / 11.34
    assert o.selenium_scale(label) < 1.0
    assert o.selenium_scale(0.0) == 0.0
    assert o.selenium_scale(label, diet_meets_requirement=False) == 0.0


def test_a_dog_makes_its_own_ascorbate_so_a_supplement_is_a_fraction_of_it() -> None:
    """A dog is not a human for vitamin C, and the model has to know it."""
    assert o.ascorbate_fractional_load(8.8) == pytest.approx(0.22, abs=0.01)
    assert o.ascorbate_fractional_load(0.0) == 0.0


def test_lymphoid_fit_hits_both_of_its_measured_constraints() -> None:
    """The lymphoid split must reproduce lymphoma's share AND its age at death.

    Two constraints, two free parameters. The share alone is not enough: scaled to 16%, an
    all-cancer-shaped hazard still has its median at 12.4 years rather than the measured 7.96,
    which is what forced the net clone growth to be fitted rather than assumed.
    """
    dog = o.DogProfile(weight_kg=30.0, age_years=10.0)
    tumour = o.canine_lymphoma_type()
    ages, lymphoid, solid, level, _params = o.fit_lymphoid_component(dog, tumour)
    other = o._noncancer_hazard(ages, level, slope=o.noncancer_slope(30.0))
    share_ly, median_ly = o._cause_specific_outcome(ages, lymphoid, other + solid)
    share_so, _ = o._cause_specific_outcome(ages, solid, other + lymphoid)
    assert share_ly / (share_ly + share_so) == pytest.approx(
        tumour.share_of_cancer_deaths, abs=0.005
    )
    assert median_ly == pytest.approx(tumour.median_age_at_death_years, abs=0.1)


def test_lymphoid_clones_turn_over_rather_than_expand() -> None:
    """The fitted lymphoid net growth must be negative, and the pool barely subcritical.

    This is the structural claim of the layer: lymphoma kills earlier than solid tumours while
    having a flatter age curve, which an expanding clone cannot do. It also sets up the thing
    the rapamycin answer turns on - the pool sits close enough to criticality that a modest
    change in clearance matters more than its size suggests.
    """
    dog = o.DogProfile(weight_kg=30.0, age_years=10.0)
    _, _, _, _, params = o.fit_lymphoid_component(dog, o.canine_lymphoma_type())
    assert params.net_growth_per_year < 0.0
    assert params.delta_per_year > params.lam_per_year
    assert 0.0 < params.delta_per_year - params.lam_per_year < 0.5


def test_lymphoid_params_reproduce_the_fitted_curve_exactly() -> None:
    """The returned parameters must regenerate the fitted hazard.

    Without this the drug effect would have to be approximated in closed form instead of run
    through the solver, and a first version that did exactly that got the relative weight of
    the promotion and clearance channels wrong.
    """
    dog = o.DogProfile(weight_kg=30.0, age_years=10.0)
    ages, lymphoid, _solid, _level, params = o.fit_lymphoid_component(dog, o.canine_lymphoma_type())
    _, regenerated = o.hazard_curve(params, horizon_years=float(ages[-1]), steps_per_year=24)
    assert np.allclose(regenerated, lymphoid, rtol=1e-8, atol=1e-18)


def test_the_transplant_warning_only_partly_transfers_to_a_dog() -> None:
    """More of PTLD being viral must mean less of it carries to a dog."""
    assert (
        o.canine_lymphoma_type(ebv_positive_fraction=0.90).transferable_immune_fraction
        < o.canine_lymphoma_type(ebv_positive_fraction=0.48).transferable_immune_fraction
    )


def test_lymphoma_promotion_multiplier_follows_the_subtype_pathway_split() -> None:
    """A T-cell-weighted breed must score above a B-cell-weighted one.

    The mTOR evidence in canine lymphoma sits on the T-cell side; the B-cell side runs on
    TRAF3 and non-canonical NF-kB, which rapamycin does not touch.
    """
    boxer = o.lymphoma_promotion_multiplier(
        {"b_cell": 0.25, "t_cell_high_grade": 0.60, "t_zone": 0.15}
    )
    rottweiler = o.lymphoma_promotion_multiplier(
        {"b_cell": 0.95, "t_cell_high_grade": 0.03, "t_zone": 0.02}
    )
    assert boxer > 1.0 > rottweiler
    assert o.lymphoma_promotion_multiplier() < 1.0


def test_weekly_rapamycin_is_protective_for_lymphoma_under_both_pk_scenarios() -> None:
    """The headline lymphoma result, with the reason it is weaker than the all-tumour one."""
    dog = o.DogProfile(weight_kg=30.0, age_years=10.0)
    promotion = o.calibrate_mtor_promotion()
    for scenario in ("enteric_patent", "immediate_release"):
        exposure = o.rapamycin_exposure(scenario)
        effect = o.AgentOncoEffect(
            agent_id="142-rapamycin",
            promotion=promotion * exposure.mtorc1_engagement,
            clearance=0.05 * exposure.mtorc1_engagement,
        )
        baseline, treated, _channels = o.lymphoma_risk(
            dog, effect, exposure=exposure, immune_channel=True
        )
        assert treated < baseline
        # Weaker than the all-tumour answer, because the lymphoid pool is not expanding.
        assert (treated - baseline) / baseline > -0.20


def test_a_finite_course_is_worth_far_less_than_a_lifelong_one() -> None:
    """Six months of an exposure must score well under the same exposure continued for life."""
    dog = o.DogProfile(weight_kg=16.0, age_years=10.0)
    effects = {"promotion": 0.02, "clearance": -0.02}
    base, _ = o.lifetime_cancer_risk(dog, start_age_years=10.0)
    short, _ = o.lifetime_cancer_risk(
        dog, effects=effects, start_age_years=10.0, until_age_years=10.5
    )
    lifelong, _ = o.lifetime_cancer_risk(dog, effects=effects, start_age_years=10.0)
    assert base < short < lifelong
    assert (short - base) < 0.25 * (lifelong - base)


def test_interspecies_dose_scales_by_metabolic_rate_not_by_mass() -> None:
    """A dose per kg must convert between species by body weight to the 0.75.

    Because the exponent is below one, the smaller animal's equivalent dose is LARGER per kg.
    Scaling linearly was what made ordinary dog food appear to sit above the trial dose.
    """
    human = o.SELECT_ALPHA_TE_MG_DAY / o.SELECT_HUMAN_KG
    small = o.metabolic_dose_equivalent(human, from_kg=o.SELECT_HUMAN_KG, to_kg=15.65)
    large = o.metabolic_dose_equivalent(human, from_kg=o.SELECT_HUMAN_KG, to_kg=30.0)
    assert small > large > human
    # Converting to the same species must change nothing.
    assert o.metabolic_dose_equivalent(
        human, from_kg=o.SELECT_HUMAN_KG, to_kg=o.SELECT_HUMAN_KG
    ) == pytest.approx(human)


def test_vitamin_e_requirement_rises_with_polyunsaturated_fat() -> None:
    """Fish oil consumes tocopherol, so a dog on it genuinely needs more."""
    plain = o.dog_vitamin_e_requirement(15.65)
    on_oil = o.dog_vitamin_e_requirement(15.65, pufa_g_per_kg_day=0.1)
    assert on_oil > plain
    # Smaller dogs need more per kg, since the requirement tracks energy use.
    assert o.dog_vitamin_e_requirement(5.0) > o.dog_vitamin_e_requirement(50.0)


def test_vitamin_e_is_u_shaped_with_its_minimum_near_the_requirement() -> None:
    """There must be a beneficial region below the requirement and harm only above it.

    Vitamin E is an essential nutrient before it is anything else, and deficiency causes the
    oxidative damage the initiation channel represents. The first version of this term had no
    beneficial region at all, which is why it read any intake as harmful.
    """
    weight = 15.65
    requirement = o.dog_vitamin_e_requirement(weight)
    below = o.vitamin_e_channels(0.5 * requirement, weight_kg=weight)
    at = o.vitamin_e_channels(requirement, weight_kg=weight)
    above = o.vitamin_e_channels(6.0 * requirement, weight_kg=weight)
    # The protective arm is complete at the requirement and goes no further.
    assert at["initiation"] < below["initiation"] < 0.0
    assert above["initiation"] == pytest.approx(at["initiation"])
    # The harmful arms switch on only above it.
    assert below["promotion"] == 0.0 and at["promotion"] == 0.0
    assert above["promotion"] > 0.0 and above["clearance"] < 0.0


def test_vitamin_e_harm_is_calibrated_to_the_measured_all_cancer_ratio() -> None:
    """The size of the harm must come from SELECT's all-site result, not its prostate one.

    A coefficient fitted to the prostate HR of 1.17 and applied to every tumour would
    contradict the all-cancer HR of 1.07 measured in the same trial on the same participants.
    The calibration is what cut the coefficients about sevenfold.
    """
    central = o.calibrate_vitamin_e_harm(o.SELECT_ALL_CANCER_HR)
    upper = o.calibrate_vitamin_e_harm(o.SELECT_ALL_CANCER_HR_BOUNDS[1])
    assert 0.0 < central < upper
    # The lower bound of the interval allows no harm at all, and must not invert the arm.
    assert o.calibrate_vitamin_e_harm(o.SELECT_ALL_CANCER_HR_BOUNDS[0]) == 0.0
    assert o.calibrate_vitamin_e_harm(1.0) == 0.0
    # Sanity: the calibrated scale must be well under the uncalibrated coefficients.
    assert central < 0.5


def test_ordinary_dog_food_no_longer_carries_most_of_the_effect() -> None:
    """The reductio that prompted this rework must not reproduce.

    Commercial dog foods range about sixfold in vitamin E and no one has reported canine
    cancer tracking that range, so moving across the whole published range of one brand's
    recipes must be a modest effect rather than a dominant one.
    """
    weight = 15.65
    dog = o.DogProfile(weight_kg=weight, age_years=10.0)
    base, _ = o.lifetime_cancer_risk(dog, start_age_years=10.0)
    results = []
    for iu_per_kg_dm in (80.0, 512.0):
        dose = iu_per_kg_dm * 20.0 / 1000.0 * o.VITAMIN_E_IU_TO_ALPHA_TE_MG
        effects = o.vitamin_e_channels(dose, weight_kg=weight)
        probability, _ = o.lifetime_cancer_risk(dog, effects=effects, start_age_years=10.0)
        results.append(100.0 * (probability - base) / base)
    spread = results[1] - results[0]
    assert 0.0 < spread < 6.0


def test_a_dog_eats_to_its_energy_need_not_to_a_fixed_weight_of_food() -> None:
    """The 20 g dry matter per kg convention overstates intake by about 1.7x.

    A dog regulates intake to its energy requirement, which scales as weight^0.75, so a
    fixed grams-per-kg figure cannot be right at more than one body weight.
    """
    for kg in (5.0, 15.65, 30.0, 60.0):
        kcal = o.DOG_MAINTENANCE_KCAL_PER_KG_075 * kg**0.75
        g_dm_per_kg = kcal / o.FRESH_FOOD_KCAL_PER_G_DRY_MATTER / kg
        assert 8.0 < g_dm_per_kg < 16.0, (kg, g_dm_per_kg)
        assert g_dm_per_kg < 20.0
    # Bigger dogs eat less per kg, which is what the old constant could not express.
    small = o.DOG_MAINTENANCE_KCAL_PER_KG_075 * 5.0**0.75 / 5.0
    large = o.DOG_MAINTENANCE_KCAL_PER_KG_075 * 60.0**0.75 / 60.0
    assert small > 1.8 * large


def test_the_two_label_bases_agree_through_the_energy_density() -> None:
    """Per kg of dry matter and per 1000 kcal must give the same dose."""
    per_dm = o.diet_dose_mg_per_kg_day(weight_kg=15.65, iu_per_kg_dry_matter=343.0)
    per_kcal = o.diet_dose_mg_per_kg_day(
        weight_kg=15.65, iu_per_1000_kcal=343.0 / o.FRESH_FOOD_KCAL_PER_G_DRY_MATTER
    )
    assert per_dm == pytest.approx(per_kcal, rel=1e-12)
    with pytest.raises(ValueError):
        o.diet_dose_mg_per_kg_day(weight_kg=15.65)
    with pytest.raises(ValueError):
        o.diet_dose_mg_per_kg_day(
            weight_kg=15.65, iu_per_kg_dry_matter=343.0, iu_per_1000_kcal=77.0
        )


def test_the_food_intake_fix_lowers_the_dietary_vitamin_e_figure() -> None:
    """Chicken & Rice was overstated; the correction is 1.6 to 1.8x depending on basis.

    On a fixed energy density the factor is exactly the intake error, 1.75x. Read off the
    label's own per-1000-kcal column it is 1.61x for this recipe, because Chicken & Rice
    is less energy dense than the six-recipe mean, so the two bases do not coincide. Both
    are reported rather than averaged.
    """
    old = 343.0 * 20.0 / 1000.0 * o.VITAMIN_E_IU_TO_ALPHA_TE_MG
    same_basis = o.diet_dose_mg_per_kg_day(weight_kg=15.65, iu_per_kg_dry_matter=343.0)
    assert old / same_basis == pytest.approx(1.75, rel=0.02)
    label_basis = o.diet_dose_mg_per_kg_day(weight_kg=15.65, iu_per_1000_kcal=77.0)
    assert old / label_basis == pytest.approx(1.61, rel=0.02)
    assert 1.8 < label_basis < 2.0


def test_the_median_misses_a_late_intervention_and_the_mean_does_not() -> None:
    """A drug started at 10 barely moves the median but does move life expectancy.

    The lifetime cancer-death share does not determine the median shift: the share
    integrates over all ages, the median is local to the 50th percentile, and a late
    intervention removes deaths that nearly all fall after it.
    """
    lam = 3.0
    dog = o.DogProfile(weight_kg=30.0, age_years=10.0)
    coefficient = o.calibrate_mtor_promotion(lam_per_year=lam)
    exposure = o.rapamycin_exposure("enteric_patent", interval_h=168.0)
    effect = o.AgentOncoEffect(
        agent_id="142-rapamycin",
        promotion=coefficient * exposure.mtorc1_engagement,
        clearance=0.05 * exposure.mtorc1_engagement,
        basis="calibrated",
    )
    result = o.cancer_risk(dog, effect, exposure=exposure, lam_per_year=lam, immune_channel=True)
    assert result.median_lifespan_gain_months < 0.5
    assert result.mean_lifespan_gain_months > 5.0 * result.median_lifespan_gain_months
    # Spread over the few dogs actually spared, the gain is in years, not months.
    assert 1.0 < result.conditional_gain_years < 4.0
    # Same effect from birth moves both, and moves them together.
    _, med, mean = o.lifetime_outcomes(
        dog, effects=result.effects, start_age_years=0.0, lam_per_year=lam
    )
    _, bmed, bmean = o.lifetime_outcomes(dog, lam_per_year=lam)
    assert 12.0 * (med - bmed) > 5.0
    assert abs(12.0 * ((med - bmed) - (mean - bmean))) < 2.0


def test_dose_scaling_alone_does_not_rescue_an_antioxidant() -> None:
    """Half-saturation sits below supplement doses, so dosing barely changes the score.

    The dietary baseline is what shrinks it, and only for agents the diet supplies.
    """
    scale, basis = o.dietary_increment_scale("031-vitamin-e", weight_kg=30.0)
    assert "increment over an ordinary diet" == basis
    assert 0.1 < scale < 0.5
    # Dosed from zero it is if anything slightly above the undosed term.
    response = o.DOSE_RESPONSES["031-vitamin-e"]
    dose = o.metabolic_dose_equivalent(
        response.anchor_dose_mg_per_kg_day, from_kg=o.SELECT_HUMAN_KG, to_kg=30.0
    )
    assert response.scale(dose) > 1.0
    # NAC is deliberately excluded from the dietary correction.
    nac_scale, nac_basis = o.dietary_increment_scale("022-n-acetylcysteine", weight_kg=30.0)
    assert "no interchangeable dietary source" in nac_basis
    assert nac_scale > scale
    # An agent with no curve is reported as undosed rather than silently scaled.
    assert o.dietary_increment_scale("059-quercetin", weight_kg=30.0) == (
        1.0,
        "undosed: no dose-response curve for this agent",
    )
