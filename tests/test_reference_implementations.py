"""Cross-check core estimators against independent, established implementations.

Each test fits the same data with RejuvenateKit and with statsmodels or scipy
and requires agreement to numerical precision. These checks guard against
errors that a self-consistent test suite cannot see.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from scipy import stats

statsmodels_meta = pytest.importorskip("statsmodels.stats.meta_analysis")
from statsmodels.regression.linear_model import OLS  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402
from statsmodels.tsa.statespace.structural import UnobservedComponents  # noqa: E402

from rejuvenatekit import (  # noqa: E402
    FusionConfig,
    FusionModel,
    Modality,
    ModalityEstimate,
    PrecisionWeightedFusion,
    RandomEffectsInterval,
)
from rejuvenatekit._small_sample import variance_corrected, welch_critical_values  # noqa: E402
from rejuvenatekit.combinations import (  # noqa: E402
    CovarianceEstimator,
    MultiplicityMethod,
    _adjust_p_values,
    _fit_regression,
)
from rejuvenatekit.genomics.concordance import holm_adjust  # noqa: E402
from rejuvenatekit.schemas import Observation, Study, Subject  # noqa: E402
from rejuvenatekit.state import (  # noqa: E402
    LinearGaussianStateConfig,
    LinearGaussianStateEstimator,
    StateChannel,
)

MODALITIES = (
    Modality.METHYLATION,
    Modality.TRANSCRIPTOMICS,
    Modality.PROTEOMICS,
    Modality.CLINICAL,
)


def _fuse(values: np.ndarray, errors: np.ndarray, config: FusionConfig):  # type: ignore[no-untyped-def]
    return PrecisionWeightedFusion(config).fuse(
        tuple(
            ModalityEstimate(modality=m, estimate=float(v), standard_error=float(e), target="t")
            for m, v, e in zip(MODALITIES, values, errors, strict=False)
        )
    )


@pytest.mark.parametrize(
    ("values", "errors"),
    [
        (np.array([-4.0, 1.0, -1.0, 0.5]), np.array([0.5, 0.6, 0.4, 0.7])),  # heterogeneous
        (np.array([-1.0, -1.1, -0.9]), np.array([0.5, 0.6, 0.4])),  # homogeneous
    ],
)
def test_random_effects_fusion_matches_statsmodels(values: np.ndarray, errors: np.ndarray) -> None:
    reference = statsmodels_meta.combine_effects(values, errors**2, method_re="chi2", use_t=True)
    frame = reference.summary_frame()
    wald = _fuse(values, errors, FusionConfig(random_effects_interval=RandomEffectsInterval.WALD))
    hartung_knapp = _fuse(values, errors, FusionConfig())
    fixed = _fuse(values, errors, FusionConfig(model=FusionModel.FIXED_EFFECT))

    assert fixed.estimate == pytest.approx(frame.loc["fixed effect", "eff"], rel=1e-10)
    assert fixed.standard_error == pytest.approx(frame.loc["fixed effect", "sd_eff"], rel=1e-10)
    if reference.tau2 <= 0:
        # statsmodels' "chi2" method reports the untruncated moment estimate, which is
        # negative when estimates agree better than chance. DerSimonian-Laird truncates
        # it at zero, so the random-effects fit collapses to the fixed-effect fit, and the
        # modified Hartung-Knapp scale is floored at 1.
        assert wald.between_modality_variance == 0.0
        for result in (wald, hartung_knapp):
            assert result.estimate == pytest.approx(fixed.estimate, rel=1e-12)
        assert wald.standard_error == pytest.approx(fixed.standard_error, rel=1e-12)
        assert hartung_knapp.standard_error == pytest.approx(fixed.standard_error, rel=1e-12)
        return

    assert wald.between_modality_variance == pytest.approx(reference.tau2, rel=1e-10)
    assert wald.estimate == pytest.approx(frame.loc["random effect", "eff"], rel=1e-10)
    assert wald.standard_error == pytest.approx(frame.loc["random effect", "sd_eff"], rel=1e-10)

    # statsmodels' "wls" row is the unmodified Hartung-Knapp-Sidik-Jonkman estimator.
    # RejuvenateKit uses the modified version, which never lets the scale drop below 1.
    assert reference.scale_hksj_re > 1
    low, high = frame.loc["random effect wls", ["ci_low", "ci_upp"]]
    assert hartung_knapp.confidence_interval == pytest.approx((low, high), rel=1e-10)
    assert hartung_knapp.standard_error == pytest.approx(
        frame.loc["random effect", "sd_eff"] * np.sqrt(reference.scale_hksj_re), rel=1e-10
    )


def test_welch_degrees_of_freedom_match_scipy() -> None:
    random = np.random.default_rng(0)
    treated, control = random.normal(1, 2, 5), random.normal(0, 1, 8)
    reference = stats.ttest_ind(treated, control, equal_var=False)
    critical = welch_critical_values(
        variance_corrected(treated)[None, :], variance_corrected(control)[None, :], 0.95
    )[0]
    assert critical == pytest.approx(stats.t.ppf(0.975, reference.df), rel=1e-10)


def test_multiplicity_adjustments_match_statsmodels() -> None:
    p_values = (0.001, 0.04, 0.03, 0.2, 0.012, 0.7)
    holm = multipletests(p_values, method="holm")[1]
    benjamini_hochberg = multipletests(p_values, method="fdr_bh")[1]
    assert holm_adjust(p_values) == pytest.approx(tuple(holm), rel=1e-12)
    assert _adjust_p_values(p_values, MultiplicityMethod.BENJAMINI_HOCHBERG) == pytest.approx(
        tuple(benjamini_hochberg), rel=1e-12
    )


@pytest.mark.parametrize(
    ("estimator", "cov_type"),
    [(CovarianceEstimator.CLASSICAL, "nonrobust"), (CovarianceEstimator.HC3, "HC3")],
)
def test_factorial_regression_matches_statsmodels_ols(
    estimator: CovarianceEstimator, cov_type: str
) -> None:
    random = np.random.default_rng(1)
    a = np.repeat([0, 1, 0, 1], 6)
    b = np.repeat([0, 0, 1, 1], 6)
    baseline = random.normal(0, 1, 24)
    design = np.column_stack([np.ones(24), a, b, a * b, baseline])
    response = design @ np.array([1.0, 0.5, 0.3, -0.4, 0.8]) + random.normal(0, 0.5 + a, 24)
    beta, covariance, degrees = _fit_regression(design, response, estimator, residual_df=24 - 5)
    reference = OLS(response, design).fit(cov_type=cov_type)
    assert beta == pytest.approx(reference.params, rel=1e-10)
    assert covariance == pytest.approx(reference.cov_params(), rel=1e-8)
    # Without clustering every coefficient is tested on the residual degrees of freedom.
    assert degrees == pytest.approx([float(reference.df_resid)] * design.shape[1])


def test_kalman_filter_and_smoother_match_statsmodels_local_level() -> None:
    """A random-walk state with daily visits and one missing day."""
    start = datetime(2026, 1, 1, tzinfo=UTC)
    values = [1.0, 1.4, np.nan, 0.6, 0.9, 1.8]
    measurement_variance, process_variance = 0.5, 0.2
    observations = tuple(
        Observation(
            subject_id="dog",
            timestamp=start + timedelta(days=day),
            modality=Modality.CLINICAL,
            feature="score",
            value=value,
            unit="normalized",
        )
        for day, value in enumerate(values)
        if not np.isnan(value)
    )
    study = Study(
        study_id="kalman",
        subjects=(Subject(subject_id="dog", cohort="c"),),
        observations=observations,
    )
    config = LinearGaussianStateConfig(
        state_names=("level",),
        channels=(
            StateChannel(
                name="score",
                modality=Modality.CLINICAL,
                feature="score",
                unit="normalized",
                loadings=(1.0,),
                measurement_variance=measurement_variance,
            ),
        ),
        continuous_dynamics=((0.0,),),
        continuous_process_covariance=((process_variance,),),
        continuous_drift=(0.0,),
        initial_mean=(0.0,),
        initial_covariance=((1.0,),),
        time_unit_days=1.0,
    )
    filtered = LinearGaussianStateEstimator(config).fit(study).filter(study)[0]
    smoothed_config = config.model_copy(update={"smooth": True})
    smoothed = LinearGaussianStateEstimator(smoothed_config).fit(study).estimate(study)[0]

    model = UnobservedComponents(np.asarray(values), level="llevel")
    model.initialize_known(np.array([0.0]), np.array([[1.0]]))
    reference = model.smooth([measurement_variance, process_variance])
    observed_days = [day for day, value in enumerate(values) if not np.isnan(value)]

    assert [item.mean[0] for item in filtered.estimates] == pytest.approx(
        reference.filtered_state[0, observed_days], rel=1e-9
    )
    assert [item.covariance[0][0] for item in filtered.estimates] == pytest.approx(
        reference.filtered_state_cov[0, 0, observed_days], rel=1e-9
    )
    assert [item.mean[0] for item in smoothed.estimates] == pytest.approx(
        reference.smoothed_state[0, observed_days], rel=1e-9
    )
    assert [item.covariance[0][0] for item in smoothed.estimates] == pytest.approx(
        reference.smoothed_state_cov[0, 0, observed_days], rel=1e-9
    )
