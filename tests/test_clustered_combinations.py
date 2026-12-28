from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import product

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import t as student_t

from rejuvenatekit.cage_design import (
    cage_randomized_factorial_power,
    recommend_cages_per_cell,
)
from rejuvenatekit.combinations import (
    AssignmentMechanism,
    CovarianceEstimator,
    FactorialCombinationAnalysis,
    FactorialCombinationConfig,
    TwoByTwoDesignConfig,
    _cluster_robust_covariance,
    _fit_regression,
    _interaction_power,
    recommend_two_by_two_design,
)
from rejuvenatekit.endpoints import (
    SubjectEndpoint,
    SubjectEndpointBatch,
    study_artifact_hash,
)
from rejuvenatekit.evidence import EffectDirection, Estimand
from rejuvenatekit.schemas import Study, Subject

START = datetime(2026, 1, 1, tzinfo=UTC)
ESTIMAND = Estimand(
    name="frailty_change",
    unit="score",
    direction=EffectDirection.LOWER_IS_BETTER,
    population="cage-housed-factorial-study",
    time_contrast="month-6-minus-baseline",
)
INTERVENTIONS = ("rapamycin", "senolytic")


def caged_fixture(
    *,
    cages_per_cell: int = 4,
    animals_per_cage: int = 4,
    intraclass_correlation: float = 0.3,
    interaction: float = 0.0,
    seed: int = 5,
    one_cage_per_cell: bool = False,
) -> tuple[Study, SubjectEndpointBatch]:
    """A 2x2 study where whole cages are assigned to cells and share a cage effect."""
    generator = np.random.default_rng(seed)
    subjects: list[Subject] = []
    endpoints: list[SubjectEndpoint] = []
    for bits in product((0, 1), repeat=2):
        active = tuple(name for name, on in zip(INTERVENTIONS, bits, strict=True) if on)
        cage_count = 1 if one_cage_per_cell else cages_per_cell
        animals = cages_per_cell * animals_per_cage // cage_count
        for cage_index in range(cage_count):
            cage = f"cage-{bits[0]}{bits[1]}-{cage_index}"
            shared = float(generator.normal(0.0, np.sqrt(intraclass_correlation)))
            for animal in range(animals):
                subject_id = f"{cage}-{animal:02d}"
                subjects.append(
                    Subject(
                        subject_id=subject_id,
                        cohort="randomized",
                        interventions=active,
                        attributes={"cage": cage, "age": 7.0},
                    )
                )
                value = (
                    1.0
                    - 2.0 * bits[0]
                    - 1.0 * bits[1]
                    + interaction * bits[0] * bits[1]
                    + shared
                    + float(generator.normal(0.0, np.sqrt(1 - intraclass_correlation)))
                )
                endpoints.append(
                    SubjectEndpoint(
                        subject_id=subject_id,
                        estimand=ESTIMAND,
                        estimate=value,
                        standard_error=0.2,
                        baseline_timestamp=START,
                        endpoint_timestamp=START + timedelta(days=180),
                        baseline_estimate=5.0,
                        provenance_id=f"endpoint:{subject_id}",
                    )
                )
    study = Study(study_id="caged-factorial", subjects=tuple(subjects), observations=())
    batch = SubjectEndpointBatch(
        study_id=study.study_id,
        batch_id="frailty-v1",
        estimand=ESTIMAND,
        endpoints=tuple(endpoints),
        source_artifact_hash=study_artifact_hash(study),
    )
    return study, batch


def config(**updates: object) -> FactorialCombinationConfig:
    values: dict[str, object] = {
        "interventions": INTERVENTIONS,
        "assignment_mechanism": AssignmentMechanism.RANDOMIZED,
        "minimum_cell_size": 4,
        "covariance_estimator": CovarianceEstimator.HC3,
    }
    values.update(updates)
    return FactorialCombinationConfig(**values)


def factorial_design(cages_per_cell: int, animals_per_cage: int) -> tuple[np.ndarray, list[str]]:
    """Return the animal-level 2x2 design matrix and one cage label per row."""
    rows, labels = [], []
    for first, second in ((0, 0), (1, 0), (0, 1), (1, 1)):
        for cage in range(cages_per_cell):
            for _ in range(animals_per_cage):
                rows.append([1.0, float(first), float(second), float(first * second)])
                labels.append(f"cage-{first}{second}-{cage}")
    return np.asarray(rows, dtype=np.float64), labels


def test_cr2_reduces_to_hc2_when_every_cluster_holds_one_observation() -> None:
    generator = np.random.default_rng(3)
    design, _ = factorial_design(3, 2)
    response = design @ np.array([1.0, 0.5, 0.3, 0.0]) + generator.normal(0, 1, len(design))
    beta = np.linalg.lstsq(design, response, rcond=None)[0]
    residuals = response - design @ beta
    bread = np.linalg.inv(design.T @ design)

    singletons = [f"singleton-{index}" for index in range(len(design))]
    covariance, _ = _cluster_robust_covariance(design, residuals, bread, singletons)

    leverage = np.einsum("ij,jk,ik->i", design, bread, design)
    adjusted = residuals / np.sqrt(1 - leverage)
    hc2 = bread @ (design.T @ (design * adjusted[:, np.newaxis] ** 2)) @ bread
    assert np.allclose(covariance, hc2, atol=1e-12)


def test_cluster_robust_degrees_of_freedom_stay_below_the_cluster_count() -> None:
    generator = np.random.default_rng(7)
    design, labels = factorial_design(5, 4)
    response = generator.normal(0, 1, len(design))
    beta = np.linalg.lstsq(design, response, rcond=None)[0]
    residuals = response - design @ beta
    bread = np.linalg.inv(design.T @ design)

    _, degrees = _cluster_robust_covariance(design, residuals, bread, labels)

    assert len(degrees) == design.shape[1]
    assert all(2 <= value < len(set(labels)) for value in degrees)


def test_a_cluster_that_coincides_with_a_design_cell_is_refused() -> None:
    study, endpoints = caged_fixture(one_cage_per_cell=True)
    analysis = FactorialCombinationAnalysis(
        config(covariance_estimator=CovarianceEstimator.CLUSTER_ROBUST, cluster_attribute="cage")
    )
    with pytest.raises(ValueError, match="collinear with the factorial design"):
        analysis.analyze(study, endpoints=endpoints)


def test_cluster_robust_widens_the_interval_the_naive_fit_reports() -> None:
    study, endpoints = caged_fixture(cages_per_cell=5, interaction=0.0)
    naive = FactorialCombinationAnalysis(config()).analyze(study, endpoints=endpoints)
    clustered = FactorialCombinationAnalysis(
        config(covariance_estimator=CovarianceEstimator.CLUSTER_ROBUST, cluster_attribute="cage")
    ).analyze(study, endpoints=endpoints)

    naive_estimate = naive.interactions[0]
    clustered_estimate = clustered.interactions[0]
    assert clustered_estimate.interaction == pytest.approx(naive_estimate.interaction)
    assert clustered_estimate.standard_error > naive_estimate.standard_error
    assert clustered_estimate.effective_degrees_of_freedom is not None
    assert clustered_estimate.effective_degrees_of_freedom < naive_estimate.degrees_of_freedom
    assert naive_estimate.effective_degrees_of_freedom is None

    naive_width = naive_estimate.confidence_interval[1] - naive_estimate.confidence_interval[0]
    clustered_width = (
        clustered_estimate.confidence_interval[1] - clustered_estimate.confidence_interval[0]
    )
    assert clustered_width > naive_width

    assert clustered.diagnostics.clusters == 20
    assert clustered.diagnostics.smallest_cluster == 4
    assert clustered.diagnostics.largest_cluster == 4
    assert clustered.diagnostics.minimum_interaction_degrees_of_freedom is not None
    assert naive.diagnostics.clusters is None


def test_the_naive_fit_overrejects_where_the_clustered_one_holds_nominal() -> None:
    """Type I error of the interaction test with a true null and real cage effects."""
    generator = np.random.default_rng(23)
    design, labels = factorial_design(8, 4)
    residual_df = len(design) - design.shape[1]
    rejections = {"hc3": 0, "cluster_robust": 0}
    replicates = 300
    cages = sorted(set(labels))
    index_of = {label: position for position, label in enumerate(cages)}
    membership = np.asarray([index_of[label] for label in labels])
    for _ in range(replicates):
        shared = generator.normal(0, np.sqrt(0.3), len(cages))
        response = shared[membership] + generator.normal(0, np.sqrt(0.7), len(design))
        for name, estimator in (
            ("hc3", CovarianceEstimator.HC3),
            ("cluster_robust", CovarianceEstimator.CLUSTER_ROBUST),
        ):
            clustered = estimator is CovarianceEstimator.CLUSTER_ROBUST
            beta, covariance, degrees = _fit_regression(
                design,
                response,
                estimator,
                residual_df,
                labels if clustered else None,
            )
            statistic = beta[3] / np.sqrt(covariance[3, 3])
            critical = float(student_t.ppf(0.975, degrees[3]))
            rejections[name] += int(abs(statistic) > critical)

    naive_rate = rejections["hc3"] / replicates
    clustered_rate = rejections["cluster_robust"] / replicates
    # The true null is rejected far too often by the independent-animal fit, and the
    # cluster-robust one sits at its nominal 5%. Bounds are loose for 300 replicates.
    assert naive_rate > 0.09
    assert clustered_rate < 0.085


def test_the_config_pairs_the_estimator_with_the_cluster_attribute() -> None:
    with pytest.raises(ValidationError, match="cluster_robust covariance requires"):
        config(covariance_estimator=CovarianceEstimator.CLUSTER_ROBUST)
    with pytest.raises(ValidationError, match="cluster_robust covariance requires"):
        config(cluster_attribute="cage")
    with pytest.raises(ValidationError, match="cannot be blank"):
        config(covariance_estimator=CovarianceEstimator.CLUSTER_ROBUST, cluster_attribute="  ")


def test_subjects_without_the_cluster_attribute_are_named() -> None:
    study, endpoints = caged_fixture(cages_per_cell=5)
    analysis = FactorialCombinationAnalysis(
        config(covariance_estimator=CovarianceEstimator.CLUSTER_ROBUST, cluster_attribute="rack")
    )
    with pytest.raises(ValueError, match="missing the 'rack' cluster attribute"):
        analysis.analyze(study, endpoints=endpoints)


def test_one_cluster_cannot_support_cluster_robust_inference() -> None:
    study, endpoints = caged_fixture(cages_per_cell=5)
    single = Study(
        study_id=study.study_id,
        subjects=tuple(
            item.model_copy(update={"attributes": {**item.attributes, "cage": "one"}})
            for item in study.subjects
        ),
        observations=(),
    )
    analysis = FactorialCombinationAnalysis(
        config(covariance_estimator=CovarianceEstimator.CLUSTER_ROBUST, cluster_attribute="cage")
    )
    with pytest.raises(ValueError, match="at least two 'cage' clusters"):
        analysis.analyze(single, endpoints=endpoints)


def test_cage_randomized_planning_agrees_with_the_independent_planner_at_one_animal() -> None:
    plan = TwoByTwoDesignConfig(
        interventions=INTERVENTIONS,
        target_interaction=1.0,
        residual_standard_deviation=1.0,
    )
    for per_cell in (5, 12, 30):
        independent = _interaction_power(per_cell, plan, 0.05)
        caged = cage_randomized_factorial_power(
            cages_per_cell=per_cell,
            animals_per_cage=1,
            standardized_interaction=1.0,
            intraclass_correlation=0.0,
        )
        assert independent == pytest.approx(caged, abs=1e-12)


def test_planning_a_caged_study_orders_more_animals_than_ignoring_the_cages() -> None:
    independent = recommend_two_by_two_design(
        TwoByTwoDesignConfig(
            interventions=INTERVENTIONS,
            target_interaction=1.0,
            residual_standard_deviation=1.0,
        )
    )
    caged = recommend_two_by_two_design(
        TwoByTwoDesignConfig(
            interventions=INTERVENTIONS,
            target_interaction=1.0,
            residual_standard_deviation=1.0,
            animals_per_cage=4,
            intraclass_correlation=0.3,
        )
    )
    assert caged.analyzable_subjects_per_cell > independent.analyzable_subjects_per_cell
    assert caged.cages_per_cell == caged.analyzable_subjects_per_cell // 4
    assert caged.design_effect == pytest.approx(1.9)
    assert independent.cages_per_cell is None
    assert independent.design_effect == 1.0
    assert "cage_level_randomization" in caged.assumptions
    assert "cage_randomized_4_animals_icc_0.3" in caged.assumptions
    assert "independent_subjects" in independent.assumptions
    assert "no_clinic_or_litter_clustering" in independent.assumptions


def test_an_intraclass_correlation_without_cage_mates_is_refused() -> None:
    with pytest.raises(ValidationError, match="no effect with one animal per cage"):
        TwoByTwoDesignConfig(
            interventions=INTERVENTIONS,
            target_interaction=1.0,
            residual_standard_deviation=1.0,
            intraclass_correlation=0.2,
        )


def test_cages_per_cell_recommendation_reaches_its_target_power() -> None:
    design = recommend_cages_per_cell(
        animals_per_cage=4,
        standardized_interaction=1.0,
        intraclass_correlation=0.15,
        target_power=0.8,
    )
    assert design.power >= 0.8
    assert design.animals_per_cell == design.cages_per_cell * 4
    assert design.degrees_of_freedom == 4 * design.cages_per_cell - 4
    below = cage_randomized_factorial_power(
        cages_per_cell=design.cages_per_cell - 1,
        animals_per_cage=4,
        standardized_interaction=1.0,
        intraclass_correlation=0.15,
    )
    assert below < 0.8
    with pytest.raises(ValueError, match="standardized_interaction must be nonzero"):
        recommend_cages_per_cell(
            animals_per_cage=4, standardized_interaction=0.0, intraclass_correlation=0.1
        )
    with pytest.raises(ValueError, match="cages_per_cell must be at least 2"):
        cage_randomized_factorial_power(
            cages_per_cell=1,
            animals_per_cage=4,
            standardized_interaction=1.0,
            intraclass_correlation=0.1,
        )


def test_the_planner_predicts_what_the_clustered_analysis_achieves() -> None:
    """The design side and the analysis side are independent, and they agree."""
    cages_per_cell, animals_per_cage, icc = 8, 4, 0.2
    design, labels = factorial_design(cages_per_cell, animals_per_cage)
    residual_df = len(design) - design.shape[1]
    cages = sorted(set(labels))
    index_of = {label: position for position, label in enumerate(cages)}
    membership = np.asarray([index_of[label] for label in labels])

    generator = np.random.default_rng(101)
    replicates, detected = 400, 0
    for _ in range(replicates):
        shared = generator.normal(0, np.sqrt(icc), len(cages))
        response = (
            shared[membership] + generator.normal(0, np.sqrt(1 - icc), len(design)) + design[:, 3]
        )
        beta, covariance, degrees = _fit_regression(
            design, response, CovarianceEstimator.CLUSTER_ROBUST, residual_df, labels
        )
        statistic = beta[3] / np.sqrt(covariance[3, 3])
        detected += int(abs(statistic) > float(student_t.ppf(0.975, degrees[3])))

    predicted = cage_randomized_factorial_power(
        cages_per_cell=cages_per_cell,
        animals_per_cage=animals_per_cage,
        standardized_interaction=1.0,
        intraclass_correlation=icc,
    )
    # 400 replicates carry a Monte Carlo standard error near 0.025.
    assert detected / replicates == pytest.approx(predicted, abs=0.07)
