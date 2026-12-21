from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import stats

from rejuvenatekit.survival import (
    combination_survival_interaction,
    compare_survival_to_control,
    restricted_mean_survival,
)


def weibull_arm(random: np.random.Generator, n: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
    lifetimes = random.weibull(2, n) * scale
    censoring = random.uniform(600, 1600, n)
    return np.minimum(lifetimes, censoring), lifetimes <= censoring


def test_rmst_matches_hand_calculation() -> None:
    # Deaths at 2 and 4 among four animals; one censored at 3; one alive past 6.
    times = [2.0, 3.0, 4.0, 8.0]
    events = [True, False, True, False]
    mean, _ = restricted_mean_survival(times, events, horizon=6.0)
    # S = 1 on [0,2), 3/4 on [2,4), 3/4 * 1/2 = 3/8 on [4,6].
    assert mean == pytest.approx(2 * 1 + 2 * 0.75 + 2 * 0.375)


def test_rmst_point_estimate_matches_lifelines() -> None:
    lifelines = pytest.importorskip("lifelines")
    from lifelines.utils import restricted_mean_survival_time

    random = np.random.default_rng(0)
    times, events = weibull_arm(random, 40, 900)
    fitter = lifelines.KaplanMeierFitter().fit(times, events)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = restricted_mean_survival_time(fitter, t=800.0)
    assert restricted_mean_survival(times, events, 800.0)[0] == pytest.approx(expected, rel=1e-6)


def test_standard_error_tracks_sampling_variability() -> None:
    random = np.random.default_rng(1)
    estimates, errors = [], []
    for _ in range(600):
        times, events = weibull_arm(random, 20, 900)
        mean, error = restricted_mean_survival(times, events, 800.0)
        estimates.append(mean)
        errors.append(error)
    assert np.mean(errors) == pytest.approx(np.std(estimates), rel=0.1)


def test_uncensored_rmst_equals_mean_of_capped_lifetimes() -> None:
    random = np.random.default_rng(2)
    times = random.weibull(2, 15) * 900
    mean, error = restricted_mean_survival(times, np.ones(15, bool), 700.0)
    capped = np.minimum(times, 700.0)
    assert mean == pytest.approx(capped.mean())
    # With the n / (n - 1) correction the SE is the ordinary standard error of the mean.
    assert error == pytest.approx(capped.std(ddof=1) / np.sqrt(15), rel=1e-9)
    raw = restricted_mean_survival(times, np.ones(15, bool), 700.0, small_sample_correction=False)
    assert raw[1] == pytest.approx(capped.std(ddof=0) / np.sqrt(15), rel=1e-9)


def test_compare_to_control_reports_rmst_difference_holm_and_log_rank() -> None:
    random = np.random.default_rng(3)
    control = weibull_arm(random, 30, 800)
    arms = {"gene_a": weibull_arm(random, 30, 1000), "gene_b": weibull_arm(random, 30, 810)}
    report = compare_survival_to_control(arms, control, horizon=900.0)

    assert [item.arm for item in report.arms] == ["gene_a", "gene_b", "control"]
    by_label = {item.label: item for item in report.contrasts}
    gene_a = by_label["gene_a - control"]
    means = {item.arm: item.restricted_mean for item in report.arms}
    assert gene_a.estimate == pytest.approx(means["gene_a"] - means["control"])
    low, high = gene_a.confidence_interval
    assert low < gene_a.estimate < high
    reference = stats.logrank(
        stats.CensoredData(
            uncensored=arms["gene_a"][0][arms["gene_a"][1]],
            right=arms["gene_a"][0][~arms["gene_a"][1]],
        ),
        stats.CensoredData(uncensored=control[0][control[1]], right=control[0][~control[1]]),
    )
    assert gene_a.log_rank_p_value == pytest.approx(reference.pvalue)
    raw = sorted(item.p_value for item in report.contrasts)
    assert max(item.adjusted_p_value or 0 for item in report.contrasts) >= raw[-1]


def test_interaction_is_the_four_cell_contrast_with_calibrated_interval() -> None:
    random = np.random.default_rng(4)
    groups = {
        name: weibull_arm(random, 25, scale)
        for name, scale in (("c", 800), ("a", 880), ("b", 860), ("ab", 950))
    }
    report = combination_survival_interaction(
        control=groups["c"],
        first=groups["a"],
        second=groups["b"],
        combination=groups["ab"],
        horizon=900.0,
        names=("rapalog", "senolytic"),
    )
    means = {item.arm: item.restricted_mean for item in report.arms}
    interaction = report.contrasts[2]
    assert interaction.estimate == pytest.approx(
        means["rapalog+senolytic"] - means["rapalog"] - means["senolytic"] + means["control"]
    )
    assert interaction.degrees_of_freedom > 3

    covered = 0
    grid = np.linspace(0, 900, 100_001)
    truth = sum(
        sign * np.trapezoid(np.exp(-((grid / scale) ** 2)), grid)
        for sign, scale in ((1, 950), (-1, 880), (-1, 860), (1, 800))
    )
    replicates = 300
    for _ in range(replicates):
        draws = {
            name: weibull_arm(random, 25, scale)
            for name, scale in (("c", 800), ("a", 880), ("b", 860), ("ab", 950))
        }
        try:
            result = combination_survival_interaction(
                control=draws["c"],
                first=draws["a"],
                second=draws["b"],
                combination=draws["ab"],
                horizon=900.0,
            )
        except ValueError:
            continue
        low, high = result.contrasts[2].confidence_interval
        covered += low <= truth <= high
    assert covered / replicates > 0.9


def test_inputs_are_validated() -> None:
    with pytest.raises(ValueError, match="horizon"):
        restricted_mean_survival([1.0, 2.0], [True, True], 0.0)
    with pytest.raises(ValueError, match="equal-length"):
        restricted_mean_survival([1.0, 2.0], [True], 5.0)
    with pytest.raises(ValueError, match="nonnegative"):
        restricted_mean_survival([-1.0, 2.0], [True, True], 5.0)
    with pytest.raises(ValueError, match="undefined there"):
        compare_survival_to_control(
            {"a": ([1.0, 2.0], [True, False])}, ([1.0, 3.0], [True, True]), horizon=5.0
        )
    with pytest.raises(ValueError, match="at least one"):
        compare_survival_to_control({}, ([1.0, 3.0], [True, True]), horizon=2.0)
    with pytest.raises(ValueError, match="differ"):
        compare_survival_to_control(
            {"control": ([1.0, 3.0], [True, True])}, ([1.0, 3.0], [True, True]), horizon=2.0
        )
    with pytest.raises(ValueError, match="distinct"):
        combination_survival_interaction(
            control=([1.0, 3.0], [True, True]),
            first=([1.0, 3.0], [True, True]),
            second=([1.0, 3.0], [True, True]),
            combination=([1.0, 3.0], [True, True]),
            horizon=2.0,
            names=("x", "x"),
        )


def test_lifespan_power_is_calibrated_and_increases_with_animals() -> None:
    from rejuvenatekit.survival import simulate_lifespan_power

    random = np.random.default_rng(5)
    controls = random.weibull(2, 300) * 900
    null = simulate_lifespan_power(
        controls, animals_per_arm=20, lifespan_extension=0.0, horizon=900.0, simulations=2000
    )
    # Only gains count as detections, so the null rate is about alpha / 2.
    assert null.power == pytest.approx(0.025, abs=0.012)
    powers = [
        simulate_lifespan_power(
            controls, animals_per_arm=n, lifespan_extension=0.15, horizon=900.0, simulations=400
        ).power
        for n in (10, 40, 120)
    ]
    assert powers[0] < powers[1] < powers[2]
    result = simulate_lifespan_power(
        controls, animals_per_arm=10, lifespan_extension=0.15, horizon=900.0, simulations=10
    )
    expected = np.mean(np.minimum(controls * 1.15, 900.0)) - np.mean(np.minimum(controls, 900.0))
    assert result.expected_rmst_gain == pytest.approx(expected)
    with pytest.raises(ValueError, match="ten"):
        simulate_lifespan_power(
            controls[:5], animals_per_arm=5, lifespan_extension=0.1, horizon=500.0
        )
    with pytest.raises(ValueError, match="horizon"):
        simulate_lifespan_power(controls, animals_per_arm=5, lifespan_extension=0.1, horizon=1e9)
