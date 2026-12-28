from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rejuvenatekit.hazard import (
    _partial_likelihood,
    assert_proportional_hazards,
    fit_cox_model,
)
from rejuvenatekit.survival import log_rank_components


def two_arm(
    generator: np.random.Generator,
    *,
    per_arm: int,
    hazard_ratio: float,
    censoring: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Exponential lifetimes under proportional hazards, with distinct event times."""
    treated = np.repeat([0.0, 1.0], per_arm)
    scale = np.where(treated == 1.0, 1 / hazard_ratio, 1.0)
    times = generator.exponential(scale=scale, size=2 * per_arm)
    events = np.ones(2 * per_arm, dtype=bool)
    if censoring > 0:
        limit = np.quantile(times, 1 - censoring)
        events = times <= limit
        times = np.minimum(times, limit)
    return times, events, pd.DataFrame({"treated": treated})


def test_the_score_test_equals_the_log_rank_statistic() -> None:
    """Independent check: at beta = 0 the Cox score test is the log-rank test."""
    generator = np.random.default_rng(1)
    times, events, covariates = two_arm(generator, per_arm=20, hazard_ratio=1.8)

    fit = fit_cox_model(times, events, covariates)
    observed_minus_expected, variance = log_rank_components(
        times, events, covariates["treated"].to_numpy() == 1.0
    )

    assert fit.score_statistic == pytest.approx(observed_minus_expected**2 / variance, rel=1e-9)


def test_newton_finds_the_maximum_a_grid_search_finds() -> None:
    generator = np.random.default_rng(3)
    times, events, covariates = two_arm(generator, per_arm=25, hazard_ratio=2.0)
    fit = fit_cox_model(times, events, covariates)

    order = np.argsort(times)
    matrix = covariates.to_numpy(dtype=np.float64)[order]
    grid = np.linspace(-2.0, 3.0, 1001)
    values = [
        _partial_likelihood(times[order], events[order], matrix, np.array([point]), "efron")[0]
        for point in grid
    ]
    assert fit.coefficients[0].coefficient == pytest.approx(grid[int(np.argmax(values))], abs=5e-3)
    assert fit.log_likelihood >= fit.null_log_likelihood


def test_a_large_study_recovers_the_hazard_ratio_it_was_simulated_with() -> None:
    generator = np.random.default_rng(7)
    times, events, covariates = two_arm(generator, per_arm=2000, hazard_ratio=1.8)

    fit = fit_cox_model(times, events, covariates)

    coefficient = fit.coefficients[0]
    assert coefficient.coefficient == pytest.approx(np.log(1.8), abs=3 * coefficient.standard_error)
    assert coefficient.hazard_ratio == pytest.approx(np.exp(coefficient.coefficient))
    low, high = coefficient.hazard_ratio_interval
    assert low < 1.8 < high
    assert coefficient.robust_standard_error is None
    assert coefficient.degrees_of_freedom is None


def test_efron_and_breslow_agree_without_ties_and_differ_with_them() -> None:
    generator = np.random.default_rng(11)
    times, events, covariates = two_arm(generator, per_arm=60, hazard_ratio=1.6)
    untied_efron = fit_cox_model(times, events, covariates, ties="efron")
    untied_breslow = fit_cox_model(times, events, covariates, ties="breslow")
    assert untied_efron.coefficients[0].coefficient == pytest.approx(
        untied_breslow.coefficients[0].coefficient, rel=1e-6
    )

    tied = np.round(times, 1) + 0.1
    tied_efron = fit_cox_model(tied, events, covariates, ties="efron")
    tied_breslow = fit_cox_model(tied, events, covariates, ties="breslow")
    assert tied_efron.coefficients[0].coefficient != pytest.approx(
        tied_breslow.coefficients[0].coefficient, rel=1e-3
    )
    # Breslow attenuates towards zero where many deaths share a time.
    assert abs(tied_breslow.coefficients[0].coefficient) < abs(
        tied_efron.coefficients[0].coefficient
    )


def test_the_proportional_hazards_test_passes_a_proportional_effect() -> None:
    generator = np.random.default_rng(13)
    times, events, covariates = two_arm(generator, per_arm=150, hazard_ratio=2.0)
    fit = fit_cox_model(times, events, covariates)
    assert fit.proportional_hazards[0].p_value > 0.05
    assert_proportional_hazards(fit)


def test_the_proportional_hazards_test_catches_an_effect_that_fades() -> None:
    """A treatment that halves the hazard early and does nothing later."""
    generator = np.random.default_rng(17)
    per_arm = 200
    control = generator.exponential(scale=1.0, size=per_arm)
    # Treated animals get a protected early period, then the control hazard.
    early = generator.exponential(scale=2.0, size=per_arm)
    treated = np.where(early < 0.8, early, 0.8 + generator.exponential(scale=1.0, size=per_arm))
    times = np.concatenate([control, treated])
    events = np.ones(2 * per_arm, dtype=bool)
    covariates = pd.DataFrame({"treated": np.repeat([0.0, 1.0], per_arm)})

    fit = fit_cox_model(times, events, covariates)

    assert fit.proportional_hazards[0].p_value < 0.01
    with pytest.raises(ValueError, match="violates proportional hazards"):
        assert_proportional_hazards(fit)
    assert_proportional_hazards(fit, minimum_p_value=1e-12)
    with pytest.raises(ValueError, match="minimum_p_value"):
        assert_proportional_hazards(fit, minimum_p_value=0.0)


def test_clustered_standard_errors_exceed_the_model_based_ones_under_frailty() -> None:
    """Cage-mates share a frailty, so the model-based error is too small."""
    generator = np.random.default_rng(19)
    cages_per_arm, animals_per_cage = 6, 5
    times, labels, treated = [], [], []
    for arm in (0.0, 1.0):
        for cage in range(cages_per_arm):
            frailty = float(np.exp(generator.normal(0.0, 0.7)))
            rate = frailty * (1.8 if arm == 1.0 else 1.0)
            for _ in range(animals_per_cage):
                times.append(float(generator.exponential(scale=1 / rate)))
                labels.append(f"cage-{int(arm)}-{cage}")
                treated.append(arm)
    covariates = pd.DataFrame({"treated": treated})
    events = np.ones(len(times), dtype=bool)

    naive = fit_cox_model(times, events, covariates)
    clustered = fit_cox_model(times, events, covariates, cluster=labels)

    assert clustered.coefficients[0].coefficient == pytest.approx(naive.coefficients[0].coefficient)
    assert clustered.coefficients[0].robust_standard_error is not None
    assert clustered.coefficients[0].robust_standard_error > naive.coefficients[0].standard_error
    assert clustered.clusters == 2 * cages_per_arm
    assert clustered.cluster_unit == "cage"
    assert clustered.coefficients[0].degrees_of_freedom == 2 * cages_per_arm - 1
    naive_width = (
        naive.coefficients[0].confidence_interval[1]
        - (naive.coefficients[0].confidence_interval[0])
    )
    clustered_width = (
        clustered.coefficients[0].confidence_interval[1]
        - (clustered.coefficients[0].confidence_interval[0])
    )
    assert clustered_width > naive_width


def test_cluster_labels_are_checked() -> None:
    generator = np.random.default_rng(23)
    times, events, covariates = two_arm(generator, per_arm=10, hazard_ratio=1.5)
    with pytest.raises(ValueError, match="one label per subject"):
        fit_cox_model(times, events, covariates, cluster=["a", "b"])
    with pytest.raises(ValueError, match="cannot be blank"):
        fit_cox_model(times, events, covariates, cluster=[" "] * len(times))
    with pytest.raises(ValueError, match="at least two cage clusters"):
        fit_cox_model(times, events, covariates, cluster=["one"] * len(times))


def test_inputs_are_validated() -> None:
    frame = pd.DataFrame({"treated": [0.0, 1.0, 0.0, 1.0]})
    with pytest.raises(ValueError, match="at least one event"):
        fit_cox_model([1.0, 2.0, 3.0, 4.0], [False] * 4, frame)
    with pytest.raises(ValueError, match="finite and positive"):
        fit_cox_model([1.0, 2.0, -3.0, 4.0], [True] * 4, frame)
    with pytest.raises(ValueError, match="events must match times"):
        fit_cox_model([1.0, 2.0, 3.0, 4.0], [True, False], frame)
    with pytest.raises(ValueError, match="one row per subject"):
        fit_cox_model([1.0, 2.0, 3.0], [True, True, True], frame)
    with pytest.raises(ValueError, match="at least one covariate"):
        fit_cox_model([1.0, 2.0, 3.0, 4.0], [True] * 4, pd.DataFrame(index=range(4)))
    with pytest.raises(ValueError, match="covariates must be finite"):
        fit_cox_model(
            [1.0, 2.0, 3.0, 4.0], [True] * 4, pd.DataFrame({"treated": [0.0, np.inf, 0.0, 1.0]})
        )
    with pytest.raises(ValueError, match="confidence_level"):
        fit_cox_model([1.0, 2.0, 3.0, 4.0], [True] * 4, frame, confidence_level=0.4)


def test_a_covariate_that_separates_the_deaths_is_refused() -> None:
    times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    events = [True, True, True, False, False, False]
    # The covariate is one exactly for the animals that died: the partial likelihood has no
    # finite maximum, and Newton walks off rather than converging.
    frame = pd.DataFrame({"treated": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]})
    with pytest.raises(ValueError, match=r"did not converge|singular"):
        fit_cox_model(times, events, frame)


def test_collinear_covariates_are_named_rather_than_fitted() -> None:
    generator = np.random.default_rng(29)
    times, events, covariates = two_arm(generator, per_arm=15, hazard_ratio=1.5)
    duplicated = covariates.assign(copy_of_treated=covariates["treated"])
    with pytest.raises(ValueError, match="collinear"):
        fit_cox_model(times, events, duplicated)


def test_cox_coefficients_match_lifelines() -> None:
    lifelines = pytest.importorskip("lifelines")

    generator = np.random.default_rng(31)
    times, events, covariates = two_arm(generator, per_arm=120, hazard_ratio=1.7, censoring=0.25)
    frame = covariates.assign(time=times, event=events.astype(int))
    reference = lifelines.CoxPHFitter().fit(frame, duration_col="time", event_col="event")

    fit = fit_cox_model(times, events, covariates, ties="efron")

    assert fit.coefficients[0].coefficient == pytest.approx(
        float(reference.params_["treated"]), rel=1e-6
    )
    assert fit.coefficients[0].standard_error == pytest.approx(
        float(reference.standard_errors_["treated"]), rel=1e-6
    )
    assert fit.log_likelihood == pytest.approx(float(reference.log_likelihood_), rel=1e-9)
