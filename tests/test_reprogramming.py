from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from rejuvenatekit.reprogramming import (
    DedifferentiationAxis,
    InductionWindow,
    LinearClock,
    ReprogrammingContrast,
    clock_exposure,
    contrasts_from_frame,
    contrasts_from_frame_subspace,
    decompose_contrast,
    decompose_contrast_subspace,
    dedifferentiation_axis,
    donors_needed_for_retained_rejuvenation,
    identity_subspace,
    recommend_induction_window,
    summarize_retained_rejuvenation,
    summarize_subspace_contrasts,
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


def axis_frame(
    *,
    axis_vector: np.ndarray,
    origin: np.ndarray,
    origin_samples: int = 3,
    target_samples: int = 2,
    noise: float = 0.0,
    seed: int = 1,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    random = np.random.default_rng(seed)
    columns: dict[str, np.ndarray] = {}
    origin_columns = []
    target_columns = []
    for index in range(origin_samples):
        name = f"fib{index}"
        origin_columns.append(name)
        columns[name] = origin + random.normal(0, noise, len(CPGS))
    for index in range(target_samples):
        name = f"ipsc{index}"
        target_columns.append(name)
        columns[name] = origin + axis_vector + random.normal(0, noise, len(CPGS))
    return pd.DataFrame(columns, index=list(CPGS)), origin_columns, target_columns


def test_decomposition_is_exact_algebra_on_a_known_mixture() -> None:
    random = np.random.default_rng(7)
    clock = linear_clock()
    origin = random.uniform(0.2, 0.8, len(CPGS))
    axis_vector = random.normal(0, 0.1, len(CPGS))
    frame, origin_columns, target_columns = axis_frame(axis_vector=axis_vector, origin=origin)
    axis = dedifferentiation_axis(
        frame, origin_columns=origin_columns, target_columns=target_columns, cpgs=clock.cpgs
    )
    assert axis.noise_variance_removed == 0.0
    assert axis.squared_norm == pytest.approx(axis.raw_squared_norm)

    # A treated profile that moves exactly 25% along the axis plus an orthogonal step.
    orthogonal = random.normal(0, 0.1, len(CPGS))
    orthogonal -= axis_vector * (axis_vector @ orthogonal) / (axis_vector @ axis_vector)
    control = pd.Series(origin, index=list(CPGS))
    treated = pd.Series(origin + 0.25 * axis_vector + orthogonal, index=list(CPGS))
    contrast = decompose_contrast(
        clock, axis, control=control, treated=treated, label="x", unit="donor-1"
    )
    assert contrast.axis_progress == pytest.approx(0.25)
    weights = clock.weights(CPGS)
    # With the identity transform, years are linear-predictor units.
    assert contrast.dedifferentiation_years == pytest.approx(0.25 * float(weights @ axis_vector))
    assert contrast.retained_years == pytest.approx(float(weights @ orthogonal))
    assert contrast.total_years == pytest.approx(
        contrast.dedifferentiation_years + contrast.retained_years
    )


def test_pure_dedifferentiation_leaves_no_retained_change() -> None:
    random = np.random.default_rng(11)
    clock = linear_clock(transform="horvath_anti_log")
    origin = random.uniform(0.2, 0.8, len(CPGS))
    axis_vector = random.normal(0, 0.1, len(CPGS))
    frame, origin_columns, target_columns = axis_frame(axis_vector=axis_vector, origin=origin)
    axis = dedifferentiation_axis(
        frame, origin_columns=origin_columns, target_columns=target_columns, cpgs=clock.cpgs
    )
    control = pd.Series(origin, index=list(CPGS))
    for fraction in (0.1, 0.4, 0.9):
        treated = pd.Series(origin + fraction * axis_vector, index=list(CPGS))
        contrast = decompose_contrast(
            clock, axis, control=control, treated=treated, label="x", unit="donor-1"
        )
        assert contrast.axis_progress == pytest.approx(fraction)
        # Everything is attributed to the axis; nothing survives as rejuvenation.
        assert contrast.retained_years == pytest.approx(0.0, abs=1e-9)
        assert contrast.dedifferentiation_years == pytest.approx(contrast.total_years)


def test_replicate_noise_correction_restores_attenuated_progress() -> None:
    random = np.random.default_rng(3)
    clock = linear_clock()
    origin = random.uniform(0.2, 0.8, len(CPGS))
    # A short axis relative to assay noise: the regime where attenuation matters.
    axis_vector = random.normal(0, 0.02, len(CPGS))
    noise = 0.02
    frame, origin_columns, target_columns = axis_frame(
        axis_vector=axis_vector, origin=origin, noise=noise, seed=4
    )
    replicate_pairs = [("rep_a", "rep_b")]
    frame["rep_a"] = origin + random.normal(0, noise, len(CPGS))
    frame["rep_b"] = origin + random.normal(0, noise, len(CPGS))
    naive = dedifferentiation_axis(
        frame, origin_columns=origin_columns, target_columns=target_columns, cpgs=clock.cpgs
    )
    corrected = dedifferentiation_axis(
        frame,
        origin_columns=origin_columns,
        target_columns=target_columns,
        cpgs=clock.cpgs,
        replicate_pairs=replicate_pairs,
    )
    assert corrected.noise_variance_removed > 0
    assert corrected.squared_norm < naive.squared_norm
    truth = float(axis_vector @ axis_vector)
    # The naive squared norm is inflated by noise; the correction moves toward the truth.
    assert naive.raw_squared_norm > truth
    assert abs(corrected.squared_norm - truth) < abs(naive.squared_norm - truth)


def test_axis_shorter_than_noise_is_refused() -> None:
    random = np.random.default_rng(5)
    origin = random.uniform(0.2, 0.8, len(CPGS))
    # A true axis of 0.001 per CpG against replicates that differ by 0.05: the
    # measured axis is noise, and reporting progress along it would be meaningless.
    frame, origin_columns, target_columns = axis_frame(
        axis_vector=np.full(len(CPGS), 0.001), origin=origin, seed=6
    )
    frame["rep_a"] = origin
    frame["rep_b"] = origin + 0.05
    with pytest.raises(ValueError, match="no longer than assay noise"):
        dedifferentiation_axis(
            frame,
            origin_columns=origin_columns,
            target_columns=target_columns,
            cpgs=CPGS,
            replicate_pairs=[("rep_a", "rep_b")],
        )


def test_clock_exposure_reports_alignment_and_full_transition() -> None:
    random = np.random.default_rng(13)
    clock = linear_clock(transform="horvath_anti_log")
    origin = random.uniform(0.2, 0.8, len(CPGS))
    weights = clock.weights(CPGS)
    # An axis parallel to the clock weights is maximally confounding.
    frame, origin_columns, target_columns = axis_frame(axis_vector=-weights, origin=origin)
    axis = dedifferentiation_axis(
        frame, origin_columns=origin_columns, target_columns=target_columns, cpgs=clock.cpgs
    )
    exposure = clock_exposure(clock, axis, reference_profile=pd.Series(origin, index=list(CPGS)))
    assert exposure.cosine == pytest.approx(-1.0)
    assert exposure.full_transition_linear_change == pytest.approx(-float(weights @ weights))
    assert exposure.full_transition_years is not None
    assert exposure.full_transition_years < 0
    # An orthogonal axis cannot move the clock at all.
    orthogonal = random.normal(0, 0.1, len(CPGS))
    orthogonal -= weights * (weights @ orthogonal) / (weights @ weights)
    frame2, origins2, targets2 = axis_frame(axis_vector=orthogonal, origin=origin, seed=14)
    axis2 = dedifferentiation_axis(
        frame2, origin_columns=origins2, target_columns=targets2, cpgs=clock.cpgs
    )
    assert clock_exposure(clock, axis2).full_transition_linear_change == pytest.approx(0, abs=1e-9)


def test_summary_averages_within_unit_and_covers_a_known_effect() -> None:
    random = np.random.default_rng(21)
    clock = linear_clock()
    weights = clock.weights(CPGS)
    origin = random.uniform(0.2, 0.8, len(CPGS))
    axis_vector = random.normal(0, 0.1, len(CPGS))
    frame, origin_columns, target_columns = axis_frame(axis_vector=axis_vector, origin=origin)
    axis = dedifferentiation_axis(
        frame, origin_columns=origin_columns, target_columns=target_columns, cpgs=clock.cpgs
    )
    rejuvenation = random.normal(0, 0.1, len(CPGS))
    rejuvenation -= axis_vector * (axis_vector @ rejuvenation) / (axis_vector @ axis_vector)
    truth = float(weights @ rejuvenation)
    covered = 0
    trials = 200
    for trial in range(trials):
        local = np.random.default_rng(1_000 + trial)
        contrasts = []
        for donor in range(4):
            base = origin + local.normal(0, 0.05, len(CPGS))
            for replicate in range(2):
                control = base + local.normal(0, 0.01, len(CPGS))
                treated = base + 0.2 * axis_vector + rejuvenation + local.normal(0, 0.01, len(CPGS))
                contrasts.append(
                    decompose_contrast(
                        clock,
                        axis,
                        control=pd.Series(control, index=list(CPGS)),
                        treated=pd.Series(treated, index=list(CPGS)),
                        label=f"d{donor}r{replicate}",
                        unit=f"donor-{donor}",
                        duration=10.0,
                    )
                )
        report = summarize_retained_rejuvenation(contrasts, clock=clock.name, axis=axis.name)
        low, high = report.retained_years_interval
        covered += low <= truth <= high
        if trial == 0:
            assert len(report.units) == 4
            assert report.degrees_of_freedom == 3
            assert len(report.unit_frame()) == 4
            assert report.axis_progress_mean == pytest.approx(0.2, abs=0.05)
    assert 0.90 <= covered / trials <= 0.99


def test_summary_requires_two_independent_units() -> None:
    random = np.random.default_rng(31)
    clock = linear_clock()
    origin = random.uniform(0.2, 0.8, len(CPGS))
    axis_vector = random.normal(0, 0.1, len(CPGS))
    frame, origin_columns, target_columns = axis_frame(axis_vector=axis_vector, origin=origin)
    axis = dedifferentiation_axis(
        frame, origin_columns=origin_columns, target_columns=target_columns, cpgs=clock.cpgs
    )
    contrasts = [
        decompose_contrast(
            clock,
            axis,
            control=pd.Series(origin, index=list(CPGS)),
            treated=pd.Series(origin + 0.1 * axis_vector, index=list(CPGS)),
            label=f"r{index}",
            unit="donor-1",
        )
        for index in range(3)
    ]
    with pytest.raises(ValueError, match="one unit only"):
        summarize_retained_rejuvenation(contrasts, clock=clock.name, axis=axis.name)
    with pytest.raises(ValueError, match="at least two contrasts"):
        summarize_retained_rejuvenation(contrasts[:1], clock=clock.name, axis=axis.name)


def make_contrast(duration: float, progress: float, retained: float) -> ReprogrammingContrast:
    return ReprogrammingContrast(
        label=f"d{duration}",
        unit="donor-1",
        duration=duration,
        control_age=50.0,
        treated_age=50.0 + retained - 5.0 * progress,
        total_years=retained - 5.0 * progress,
        axis_progress=progress,
        dedifferentiation_years=-5.0 * progress,
        retained_years=retained,
        shared_cpgs=10,
    )


def test_induction_window_finds_the_last_safe_duration() -> None:
    contrasts = [
        make_contrast(9.0, 0.03, -4.0),
        make_contrast(11.0, 0.04, -6.0),
        make_contrast(15.0, 0.38, -8.0),
    ]
    window = recommend_induction_window(contrasts, maximum_axis_progress=0.1)
    assert window.recommended_duration == 11.0
    assert window.first_exceeding_duration == 15.0
    assert window.retained_years_at_recommended == pytest.approx(-6.0)
    assert window.durations == (9.0, 11.0, 15.0)
    # Nothing is safe at a strict ceiling.
    strict = recommend_induction_window(contrasts, maximum_axis_progress=0.01)
    assert strict.recommended_duration is None
    assert strict.first_exceeding_duration == 9.0
    with pytest.raises(ValueError, match="must lie in"):
        recommend_induction_window(contrasts, maximum_axis_progress=1.5)
    with pytest.raises(ValueError, match="needs contrasts with durations"):
        recommend_induction_window(
            [make_contrast(9.0, 0.03, -4.0).model_copy(update={"duration": None})]
        )


def test_power_grows_with_effect_and_matches_simulation() -> None:
    from scipy.stats import ttest_1samp

    donors = donors_needed_for_retained_rejuvenation(
        retained_years=-10.0, donor_standard_deviation=15.4
    )
    assert donors == 21
    assert (
        donors_needed_for_retained_rejuvenation(retained_years=-20.0, donor_standard_deviation=15.4)
        < donors
    )
    random = np.random.default_rng(2)
    rejections = 0
    simulations = 4_000
    for _ in range(simulations):
        sample = random.normal(-10.0, 15.4, donors)
        rejections += bool(ttest_1samp(sample, 0.0).pvalue < 0.05)
    assert rejections / simulations == pytest.approx(0.8, abs=0.03)
    with pytest.raises(ValueError):
        donors_needed_for_retained_rejuvenation(retained_years=0.0, donor_standard_deviation=1.0)
    with pytest.raises(ValueError):
        donors_needed_for_retained_rejuvenation(retained_years=1.0, donor_standard_deviation=0.0)
    with pytest.raises(ValueError, match="not reachable"):
        donors_needed_for_retained_rejuvenation(
            retained_years=0.01, donor_standard_deviation=10.0, maximum_donors=5
        )


def test_models_and_inputs_are_validated() -> None:
    with pytest.raises(ValidationError):
        LinearClock(name="c", coefficients=(("cg1", 0.0), ("cg1", 1.0)))
    with pytest.raises(ValidationError):
        LinearClock(name="c", coefficients=(("cg1", 0.0), ("cg2", 0.0)))
    clock = linear_clock()
    with pytest.raises(ValueError, match="no weight for"):
        clock.weights(["cg99999999"])
    random = np.random.default_rng(41)
    origin = random.uniform(0.2, 0.8, len(CPGS))
    frame, origin_columns, target_columns = axis_frame(
        axis_vector=random.normal(0, 0.1, len(CPGS)), origin=origin
    )
    with pytest.raises(ValueError, match="at least one origin"):
        dedifferentiation_axis(frame, origin_columns=[], target_columns=target_columns, cpgs=CPGS)
    with pytest.raises(ValueError, match="must be disjoint"):
        dedifferentiation_axis(
            frame,
            origin_columns=origin_columns,
            target_columns=[*target_columns, origin_columns[0]],
            cpgs=CPGS,
        )
    with pytest.raises(ValueError, match="is not in the methylation frame"):
        dedifferentiation_axis(
            frame, origin_columns=["absent"], target_columns=target_columns, cpgs=CPGS
        )
    with pytest.raises(ValueError, match="identical"):
        dedifferentiation_axis(
            frame,
            origin_columns=origin_columns[:1],
            target_columns=origin_columns[1:2],
            cpgs=CPGS,
        )
    with pytest.raises(ValueError, match="at least 2 are required"):
        dedifferentiation_axis(
            frame, origin_columns=origin_columns, target_columns=target_columns, cpgs=["cg1"]
        )
    axis = dedifferentiation_axis(
        frame, origin_columns=origin_columns, target_columns=target_columns, cpgs=CPGS
    )
    with pytest.raises(ValueError, match="does not cover"):
        axis.restricted(["cg99999999"])
    with pytest.raises(ValidationError, match="one coordinate per CpG"):
        DedifferentiationAxis(
            name="a",
            cpgs=("cg1", "cg2", "cg3"),
            direction=(1.0, 1.0),
            squared_norm=1.0,
            raw_squared_norm=1.0,
            origin_samples=1,
            target_samples=1,
            noise_variance_removed=0.0,
        )
    with pytest.raises(ValidationError, match="cannot exceed the raw value"):
        DedifferentiationAxis(
            name="a",
            cpgs=("cg1", "cg2"),
            direction=(1.0, 1.0),
            squared_norm=5.0,
            raw_squared_norm=1.0,
            origin_samples=1,
            target_samples=1,
            noise_variance_removed=0.0,
        )
    with pytest.raises(ValidationError, match="must sum to the total"):
        ReprogrammingContrast(
            label="x",
            unit="u",
            control_age=50.0,
            treated_age=40.0,
            total_years=-10.0,
            axis_progress=0.1,
            dedifferentiation_years=-1.0,
            retained_years=-1.0,
            shared_cpgs=10,
        )
    with pytest.raises(ValidationError, match="treated age minus control age"):
        ReprogrammingContrast(
            label="x",
            unit="u",
            control_age=50.0,
            treated_age=40.0,
            total_years=-5.0,
            axis_progress=0.1,
            dedifferentiation_years=-2.0,
            retained_years=-3.0,
            shared_cpgs=10,
        )


def test_predicted_age_and_frame_helper_round_trip() -> None:
    random = np.random.default_rng(51)
    clock = linear_clock(transform="horvath_anti_log")
    origin = random.uniform(0.2, 0.8, len(CPGS))
    axis_vector = random.normal(0, 0.1, len(CPGS))
    frame, origin_columns, target_columns = axis_frame(axis_vector=axis_vector, origin=origin)
    frame["treated"] = origin + 0.2 * axis_vector
    frame["control"] = origin
    axis = dedifferentiation_axis(
        frame, origin_columns=origin_columns, target_columns=target_columns, cpgs=clock.cpgs
    )
    ages = clock.predicted_age(frame)
    assert set(ages.index) == set(frame.columns)
    assert ages["treated"] < ages["control"] or ages["treated"] > ages["control"]
    contrasts = contrasts_from_frame(
        clock,
        axis,
        frame,
        [{"treated": "treated", "control": "control", "unit": "donor-1", "duration": 10}],
    )
    assert len(contrasts) == 1
    assert contrasts[0].duration == 10.0
    assert contrasts[0].label == "treated vs control"
    assert contrasts[0].axis_progress == pytest.approx(0.2)
    assert (
        InductionWindow(
            maximum_axis_progress=0.1,
            durations=(10.0,),
            axis_progress_by_duration=(0.2,),
            retained_years_by_duration=(-1.0,),
        ).recommended_duration
        is None
    )


def test_dataset_adapter_streams_filters_and_verifies(tmp_path, monkeypatch) -> None:
    import gzip
    import hashlib
    import io

    from rejuvenatekit.datasets import reprogramming as adapter

    body = (
        b"ID_REF,sampleA,Detection Pval,sampleB,Detection Pval\n"
        b"cg00000001,0.1, 0.0,0.2, 0.0\n"
        b"cg99999999,0.3, 0.0,0.4, 0.0\n"
        b"cg00000002,0.5, 0.0,0.6, 0.0\n"
    )
    payload = gzip.compress(body)
    digest = hashlib.sha256(payload).hexdigest()
    series = adapter.ReprogrammingSeries(
        accession="GSETEST",
        url="https://example.invalid/m.gz",
        sha256=digest,
        description="test",
    )
    monkeypatch.setitem(adapter.REPROGRAMMING_SERIES, "continuous", series)

    class FakeResponse(io.BytesIO):
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    monkeypatch.setattr(adapter, "urlopen", lambda *a, **k: FakeResponse(payload))
    target = tmp_path / "filtered.csv"
    adapter.download_reprogramming_methylation("continuous", ["cg00000001", "cg00000002"], target)
    frame = adapter.read_reprogramming_methylation(target)
    assert list(frame.index) == ["cg00000001", "cg00000002"]
    assert list(frame.columns) == ["sampleA", "sampleB"]
    assert frame.loc["cg00000002", "sampleB"] == pytest.approx(0.6)

    # A changed upstream file is refused, and nothing is left behind.
    bad = adapter.ReprogrammingSeries(
        accession="GSETEST", url=series.url, sha256="0" * 64, description="test"
    )
    monkeypatch.setitem(adapter.REPROGRAMMING_SERIES, "continuous", bad)
    with pytest.raises(ValueError, match="checksum mismatch"):
        adapter.download_reprogramming_methylation(
            "continuous", ["cg00000001"], tmp_path / "other.csv"
        )
    assert not (tmp_path / "other.csv").exists()
    assert not list(tmp_path.glob("*.partial"))

    monkeypatch.setitem(adapter.REPROGRAMMING_SERIES, "continuous", series)
    with pytest.raises(ValueError, match="none of the requested CpGs"):
        adapter.download_reprogramming_methylation(
            "continuous", ["cg12121212"], tmp_path / "empty.csv"
        )
    with pytest.raises(ValueError, match="unknown arm"):
        adapter.download_reprogramming_methylation("middle", ["cg1"], tmp_path / "x.csv")
    with pytest.raises(ValueError, match="at least one CpG"):
        adapter.download_reprogramming_methylation("continuous", [], tmp_path / "x.csv")
    (tmp_path / "novalues.csv").write_text("ID_REF,Detection Pval\ncg1,0.0\n")
    with pytest.raises(ValueError, match="no methylation columns"):
        adapter.read_reprogramming_methylation(tmp_path / "novalues.csv")


def test_pinned_series_checksums_are_recorded() -> None:
    from rejuvenatekit.datasets import REPROGRAMMING_SERIES

    assert set(REPROGRAMMING_SERIES) == {"continuous", "transient"}
    for series in REPROGRAMMING_SERIES.values():
        assert re.fullmatch(r"[0-9a-f]{64}", series.sha256)
        assert series.url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/series/")


def subspace_frame(
    directions: dict[str, np.ndarray], origin: np.ndarray, *, noise: float = 0.0, seed: int = 61
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Build reference samples for several directions, each with its own samples."""
    random = np.random.default_rng(seed)
    columns: dict[str, np.ndarray] = {"shared_origin": origin.copy()}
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


def test_subspace_with_one_direction_matches_the_single_axis() -> None:
    random = np.random.default_rng(71)
    clock = linear_clock(transform="horvath_anti_log")
    origin = random.uniform(0.2, 0.8, len(CPGS))
    vector = random.normal(0, 0.1, len(CPGS))
    frame, specification = subspace_frame({"pluripotency": vector}, origin)
    subspace = identity_subspace(frame, directions=specification, cpgs=clock.cpgs)
    axis = dedifferentiation_axis(
        frame,
        origin_columns=["pluripotency_origin0", "pluripotency_origin1"],
        target_columns=["pluripotency_target0", "pluripotency_target1"],
        cpgs=clock.cpgs,
    )
    treated = pd.Series(origin + 0.3 * vector + random.normal(0, 0.01, len(CPGS)), index=list(CPGS))
    control = pd.Series(origin, index=list(CPGS))
    single = decompose_contrast(clock, axis, control=control, treated=treated, label="x", unit="u")
    multiple = decompose_contrast_subspace(
        clock, subspace, control=control, treated=treated, label="x", unit="u"
    )
    assert multiple.progress[0][1] == pytest.approx(single.axis_progress)
    assert multiple.identity_years == pytest.approx(single.dedifferentiation_years)
    assert multiple.retained_years == pytest.approx(single.retained_years)
    assert multiple.condition_number == pytest.approx(1.0)


def test_subspace_absorbs_a_second_confounder_the_single_axis_misses() -> None:
    random = np.random.default_rng(73)
    clock = linear_clock()
    weights = clock.weights(CPGS)
    origin = random.uniform(0.2, 0.8, len(CPGS))
    pluripotency = random.normal(0, 0.1, len(CPGS))
    culture = random.normal(0, 0.1, len(CPGS))
    # Make the confounder orthogonal to the axis, so one axis cannot see it at all.
    culture -= pluripotency * (pluripotency @ culture) / (pluripotency @ pluripotency)
    frame, specification = subspace_frame(
        {"pluripotency": pluripotency, "culture": culture}, origin
    )
    subspace = identity_subspace(frame, directions=specification, cpgs=clock.cpgs)
    assert subspace.direction_names == ("pluripotency", "culture")
    assert subspace.condition_number == pytest.approx(1.0, abs=0.01)
    axis = dedifferentiation_axis(
        frame,
        origin_columns=["pluripotency_origin0", "pluripotency_origin1"],
        target_columns=["pluripotency_target0", "pluripotency_target1"],
        cpgs=clock.cpgs,
    )
    control = pd.Series(origin, index=list(CPGS))
    treated = pd.Series(origin + 0.2 * pluripotency + 0.5 * culture, index=list(CPGS))
    single = decompose_contrast(clock, axis, control=control, treated=treated, label="x", unit="u")
    multiple = decompose_contrast_subspace(
        clock, subspace, control=control, treated=treated, label="x", unit="u"
    )
    # One axis attributes only the pluripotency part and calls the rest rejuvenation.
    assert single.retained_years == pytest.approx(0.5 * float(weights @ culture), abs=1e-6)
    # The subspace recovers both coordinates and leaves nothing retained.
    assert dict(multiple.progress)["pluripotency"] == pytest.approx(0.2, abs=1e-6)
    assert dict(multiple.progress)["culture"] == pytest.approx(0.5, abs=1e-6)
    assert multiple.retained_years == pytest.approx(0.0, abs=1e-6)
    assert sum(value for _, value in multiple.attributable_years) == pytest.approx(
        multiple.identity_years
    )


def test_subspace_refuses_directions_shorter_than_noise_and_names_them() -> None:
    random = np.random.default_rng(79)
    origin = random.uniform(0.2, 0.8, len(CPGS))
    frame, specification = subspace_frame(
        {
            "pluripotency": random.normal(0, 0.1, len(CPGS)),
            "culture": np.full(len(CPGS), 0.0005),
        },
        origin,
    )
    frame["rep_a"] = origin
    frame["rep_b"] = origin + 0.05
    with pytest.raises(ValueError, match=r"shorter than assay noise.*culture"):
        identity_subspace(
            frame,
            directions=specification,
            cpgs=CPGS,
            replicate_pairs=[("rep_a", "rep_b")],
        )
    duplicated = [
        specification[0],
        {**specification[0], "name": "copy"},
    ]
    with pytest.raises(ValueError, match="collinear"):
        identity_subspace(frame, directions=duplicated, cpgs=CPGS)


def test_subspace_noise_correction_covers_shared_reference_samples() -> None:
    random = np.random.default_rng(83)
    origin = random.uniform(0.2, 0.8, len(CPGS))
    first = random.normal(0, 0.1, len(CPGS))
    second = random.normal(0, 0.1, len(CPGS))
    frame = pd.DataFrame(
        {
            "shared": origin,
            "a": origin + first,
            "b": origin + second,
            "rep_a": origin,
            "rep_b": origin + 0.02,
        },
        index=list(CPGS),
    )
    # Both directions start from the same sample, so their estimates share its noise.
    specification = [
        {"name": "first", "origin": ["shared"], "target": ["a"]},
        {"name": "second", "origin": ["shared"], "target": ["b"]},
    ]
    subspace = identity_subspace(
        frame,
        directions=specification,
        cpgs=CPGS,
        replicate_pairs=[("rep_a", "rep_b")],
    )
    raw = np.asarray(subspace.raw_gram)
    corrected = np.asarray(subspace.gram)
    # The shared sample enters both directions with weight -1, so the off-diagonal
    # noise term is the full summed variance, not zero.
    assert corrected[0][1] < raw[0][1]
    assert raw[0][1] - corrected[0][1] == pytest.approx(subspace.noise_variance_per_cpg, rel=1e-9)
    assert raw[0][0] - corrected[0][0] == pytest.approx(
        2 * subspace.noise_variance_per_cpg, rel=1e-9
    )


def test_subspace_summary_and_frame_helper() -> None:
    random = np.random.default_rng(89)
    clock = linear_clock()
    origin = random.uniform(0.2, 0.8, len(CPGS))
    pluripotency = random.normal(0, 0.1, len(CPGS))
    culture = random.normal(0, 0.1, len(CPGS))
    frame, specification = subspace_frame(
        {"pluripotency": pluripotency, "culture": culture}, origin
    )
    for donor in range(3):
        base = origin + random.normal(0, 0.02, len(CPGS))
        frame[f"control{donor}"] = base
        frame[f"treated{donor}"] = base + 0.2 * pluripotency + 0.3 * culture
    subspace = identity_subspace(frame, directions=specification, cpgs=clock.cpgs)
    contrasts = contrasts_from_frame_subspace(
        clock,
        subspace,
        frame,
        [
            {
                "treated": f"treated{donor}",
                "control": f"control{donor}",
                "unit": f"donor-{donor}",
                "duration": 10,
            }
            for donor in range(3)
        ],
    )
    assert len(contrasts) == 3
    report = summarize_subspace_contrasts(contrasts, clock=clock.name, subspace=subspace.name)
    assert len(report.units) == 3
    assert report.retained_years_mean == pytest.approx(0.0, abs=1e-6)
    assert report.axis_progress_mean == pytest.approx(0.2, abs=1e-6)
    with pytest.raises(ValueError, match="at least two contrasts"):
        summarize_subspace_contrasts(contrasts[:1], clock=clock.name, subspace=subspace.name)
    with pytest.raises(ValueError, match="at least one direction"):
        identity_subspace(frame, directions=[], cpgs=clock.cpgs)
    with pytest.raises(ValueError, match="needs origin and target"):
        identity_subspace(
            frame, directions=[{"name": "x", "origin": [], "target": ["a"]}], cpgs=clock.cpgs
        )
    with pytest.raises(ValueError, match="reuses a sample"):
        identity_subspace(
            frame,
            directions=[{"name": "x", "origin": ["control0"], "target": ["control0"]}],
            cpgs=clock.cpgs,
        )
    with pytest.raises(ValueError, match="not in the methylation frame"):
        identity_subspace(
            frame,
            directions=[{"name": "x", "origin": ["absent"], "target": ["control0"]}],
            cpgs=clock.cpgs,
        )
    with pytest.raises(ValueError, match="does not cover"):
        subspace.matrix(["cg99999999"])
