from __future__ import annotations

import re

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from pydantic import ValidationError

from rejuvenatekit.reprogramming import (
    CallableClock,
    DedifferentiationAxis,
    InductionWindow,
    LinearClock,
    ReprogrammingContrast,
    axis_agreement,
    borrowed_axis_bias,
    clock_exposure,
    composition_subspace,
    contrasts_from_frame,
    contrasts_from_frame_subspace,
    control_subspace,
    decompose_contrast,
    decompose_contrast_counterfactual,
    decompose_contrast_subspace,
    decompose_contrasts_held_out_controls,
    dedifferentiation_axis,
    donors_needed_for_retained_rejuvenation,
    identity_subspace,
    recommend_induction_window,
    retained_noise_budget,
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

    assert set(REPROGRAMMING_SERIES) == {
        "age_reference",
        "blood_reference",
        "continuous",
        "insc_conversion",
        "mammalian_reference",
        "mouse_in_vivo",
        "mrna_transient",
        "time_course",
        "transient",
    }
    prefix = "https://ftp.ncbi.nlm.nih.gov/geo/series/"
    for series in REPROGRAMMING_SERIES.values():
        assert series.layout in {
            "beta",
            "beta_parts",
            "signal_intensities",
            "series_matrix",
        }
        if series.parts:
            # A split series pins every part, so a reprocessed block cannot slip through
            # on the strength of its siblings still matching.
            assert not series.url and not series.sha256
            assert series.layout == "beta_parts"
            for url, digest in series.parts:
                assert re.fullmatch(r"[0-9a-f]{64}", digest)
                assert url.startswith(prefix)
            assert len({digest for _, digest in series.parts}) == len(series.parts)
        else:
            assert re.fullmatch(r"[0-9a-f]{64}", series.sha256)
            assert series.url.startswith(prefix)


def test_a_series_must_pin_exactly_one_kind_of_source() -> None:
    """Neither source, or both at once, would leave a download silently unverified."""
    from rejuvenatekit.datasets.reprogramming import ReprogrammingSeries

    with pytest.raises(ValueError, match="either url and sha256, or parts"):
        ReprogrammingSeries(accession="X", description="d")
    with pytest.raises(ValueError, match="either url and sha256, or parts"):
        ReprogrammingSeries(
            accession="X", description="d", url="u", sha256="s", parts=(("a", "b"),)
        )
    with pytest.raises(ValueError, match="needs layout 'beta_parts'"):
        ReprogrammingSeries(accession="X", description="d", parts=(("a", "b"),))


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


def test_counterfactual_matches_the_algebraic_split_for_a_linear_clock() -> None:
    random = np.random.default_rng(101)
    clock = linear_clock(transform="horvath_anti_log")
    origin = random.uniform(0.3, 0.7, len(CPGS))
    pluripotency = random.normal(0, 0.05, len(CPGS))
    culture = random.normal(0, 0.05, len(CPGS))
    frame, specification = subspace_frame(
        {"pluripotency": pluripotency, "culture": culture}, origin
    )
    subspace = identity_subspace(frame, directions=specification, cpgs=clock.cpgs)
    control = pd.Series(origin, index=list(CPGS))
    treated = pd.Series(
        origin + 0.2 * pluripotency + 0.3 * culture + random.normal(0, 0.01, len(CPGS)),
        index=list(CPGS),
    )
    algebraic = decompose_contrast_subspace(
        clock, subspace, control=control, treated=treated, label="x", unit="u"
    )
    counterfactual = decompose_contrast_counterfactual(
        clock,
        subspace,
        control=control,
        treated=treated,
        label="x",
        unit="u",
        clip_to_unit_interval=False,
    )
    assert counterfactual.clipped_values == 0
    assert counterfactual.retained_years == pytest.approx(algebraic.retained_years, abs=1e-9)
    assert counterfactual.identity_years == pytest.approx(algebraic.identity_years, abs=1e-9)
    for (name, first), (other, second) in zip(
        counterfactual.attributable_years, algebraic.attributable_years, strict=True
    ):
        assert name == other
        assert first == pytest.approx(second, abs=1e-9)


def test_counterfactual_handles_a_nonlinear_clock_and_clipping() -> None:
    random = np.random.default_rng(103)
    reference = linear_clock()
    weights = reference.weights(CPGS)
    origin = random.uniform(0.3, 0.7, len(CPGS))
    pluripotency = random.normal(0, 0.05, len(CPGS))
    frame, specification = subspace_frame({"pluripotency": pluripotency}, origin)
    subspace = identity_subspace(frame, directions=specification, cpgs=CPGS)

    def squashed(profiles: pd.DataFrame) -> pd.Series:
        linear = profiles.loc[list(CPGS)].to_numpy(dtype=np.float64).T @ weights
        return pd.Series(60 / (1 + np.exp(-4 * linear)), index=profiles.columns)

    clock = CallableClock(name="squashed", cpgs=tuple(CPGS), predict=squashed)
    control = pd.Series(origin, index=list(CPGS))
    # Pure movement along the axis: a nonlinear clock must still attribute all of it.
    treated = pd.Series(origin + 0.4 * pluripotency, index=list(CPGS))
    contrast = decompose_contrast_counterfactual(
        clock, subspace, control=control, treated=treated, label="x", unit="u"
    )
    assert dict(contrast.progress)["pluripotency"] == pytest.approx(0.4)
    assert contrast.retained_years == pytest.approx(0.0, abs=1e-9)
    assert contrast.total_years == pytest.approx(contrast.identity_years, abs=1e-9)

    # A counterfactual that leaves [0, 1] is clipped and the count is reported.
    extreme = pd.Series(np.full(len(CPGS), 0.99), index=list(CPGS))
    clipped = decompose_contrast_counterfactual(
        clock,
        subspace,
        control=extreme,
        treated=pd.Series(extreme.to_numpy() + 2 * pluripotency, index=list(CPGS)),
        label="x",
        unit="u",
    )
    assert clipped.clipped_values > 0

    def wrong_samples(profiles: pd.DataFrame) -> pd.Series:
        return pd.Series([1.0], index=["unexpected"])

    broken = CallableClock(name="broken", cpgs=tuple(CPGS), predict=wrong_samples)
    with pytest.raises(ValueError, match="ages for different samples"):
        decompose_contrast_counterfactual(
            broken, subspace, control=control, treated=treated, label="x", unit="u"
        )

    def array_output(profiles: pd.DataFrame) -> pd.Series:
        return np.zeros(len(profiles.columns))  # type: ignore[return-value]

    coerced = CallableClock(name="array", cpgs=tuple(CPGS), predict=array_output)
    result = decompose_contrast_counterfactual(
        coerced, subspace, control=control, treated=treated, label="x", unit="u"
    )
    assert result.total_years == pytest.approx(0.0)


def test_noise_budget_separates_assay_noise_from_biology() -> None:
    random = np.random.default_rng(107)
    clock = linear_clock()
    origin = random.uniform(0.3, 0.7, len(CPGS))
    pluripotency = random.normal(0, 0.05, len(CPGS))
    frame, specification = subspace_frame({"pluripotency": pluripotency}, origin)
    noise = 0.01
    frame["rep_a"] = origin + random.normal(0, noise, len(CPGS))
    frame["rep_b"] = origin + random.normal(0, noise, len(CPGS))
    subspace = identity_subspace(
        frame,
        directions=specification,
        cpgs=clock.cpgs,
        replicate_pairs=[("rep_a", "rep_b")],
    )
    assert len(subspace.variance_per_cpg) == len(subspace.cpgs)
    contrasts = []
    for donor in range(6):
        base = origin + random.normal(0, 0.02, len(CPGS))
        for replicate in range(2):
            frame[f"c{donor}_{replicate}"] = base + random.normal(0, noise, len(CPGS))
            frame[f"t{donor}_{replicate}"] = (
                base + 0.2 * pluripotency + random.normal(0, noise, len(CPGS))
            )
            contrasts.append(
                decompose_contrast_subspace(
                    clock,
                    subspace,
                    control=frame[f"c{donor}_{replicate}"],
                    treated=frame[f"t{donor}_{replicate}"],
                    label=f"d{donor}r{replicate}",
                    unit=f"donor-{donor}",
                )
            )
    budget = retained_noise_budget(clock, subspace, contrasts)
    assert budget.units == 6
    assert budget.technical_standard_deviation > 0
    # Here the truth is purely technical: no biological spread was simulated in the
    # retained direction, so the technical floor should explain most of the scatter.
    assert budget.technical_share_of_variance > 0.4
    assert budget.biological_standard_deviation < budget.observed_standard_deviation
    # Averaging more arrays lowers the technical floor as 1/sqrt(r).
    doubled = retained_noise_budget(clock, subspace, contrasts, replicates_per_profile=4)
    assert doubled.technical_standard_deviation == pytest.approx(
        budget.technical_standard_deviation / 2, rel=1e-9
    )
    targeted = retained_noise_budget(clock, subspace, contrasts, target_retained_years=-1.0)
    assert targeted.donors_for_target is not None and targeted.donors_for_target >= 2
    with pytest.raises(ValueError, match="no per-CpG variances"):
        retained_noise_budget(
            clock,
            identity_subspace(frame, directions=specification, cpgs=clock.cpgs),
            contrasts,
        )
    with pytest.raises(ValueError, match="replicates_per_profile"):
        retained_noise_budget(clock, subspace, contrasts, replicates_per_profile=0)
    with pytest.raises(ValueError, match="at least two contrasts"):
        retained_noise_budget(clock, subspace, contrasts[:1])
    with pytest.raises(ValueError, match="at least two units"):
        retained_noise_budget(clock, subspace, [contrasts[0], contrasts[1]])


def _control_frame(
    random: np.random.Generator,
    *,
    drift: npt.NDArray[np.float64] | None,
    noise: float = 0.01,
    donors: int = 3,
    times: int = 4,
) -> tuple[pd.DataFrame, list[str], dict[str, str], npt.NDArray[np.float64]]:
    """Controls that drift along one direction, plus replicate pairs for the floor."""
    origin = random.uniform(0.3, 0.7, len(CPGS))
    frame = pd.DataFrame(index=list(CPGS))
    columns: list[str] = []
    labels: dict[str, str] = {}
    for donor in range(donors):
        base = origin + random.normal(0, 0.03, len(CPGS))
        for time in range(times):
            name = f"ctrl-{donor}-{time}"
            moved = base.copy()
            if drift is not None:
                moved = moved + (time - (times - 1) / 2) * drift
            frame[name] = moved + random.normal(0, noise, len(CPGS))
            columns.append(name)
            labels[name] = f"donor-{donor}"
    frame["rep_a"] = origin + random.normal(0, noise, len(CPGS))
    frame["rep_b"] = origin + random.normal(0, noise, len(CPGS))
    return frame, columns, labels, origin


def test_control_subspace_recovers_a_drift_nobody_named() -> None:
    random = np.random.default_rng(211)
    drift = random.normal(0, 0.05, len(CPGS))
    frame, columns, labels, _ = _control_frame(random, drift=drift)
    fit = control_subspace(
        frame,
        control_columns=columns,
        cpgs=CPGS,
        replicate_pairs=[("rep_a", "rep_b")],
        group_labels=labels,
        null_draws=50,
    )
    assert fit.rank == 1
    assert fit.degrees_of_freedom == len(columns) - 3
    assert fit.squared_lengths[0] > fit.null_thresholds[0]
    assert fit.squared_lengths[fit.rank] <= fit.null_thresholds[fit.rank]
    recovered = np.asarray(fit.subspace.directions[0].coordinates, dtype=np.float64)
    unit = drift / np.linalg.norm(drift)
    assert abs(float(recovered @ unit / np.linalg.norm(recovered))) > 0.95
    # The direction is a weighted sum of the control samples, exactly.
    weights = dict(fit.subspace.directions[0].sample_weights)
    rebuilt = sum(
        weight * frame.loc[list(CPGS), column].to_numpy(dtype=np.float64)
        for column, weight in weights.items()
    )
    assert np.allclose(rebuilt, recovered, atol=1e-9)
    assert fit.subspace.variance_per_cpg


def test_control_subspace_refuses_noise_and_respects_a_rank_cap() -> None:
    random = np.random.default_rng(223)
    frame, columns, labels, _ = _control_frame(random, drift=None, noise=0.03)
    with pytest.raises(ValueError, match="no control direction exceeds"):
        control_subspace(
            frame,
            control_columns=columns,
            cpgs=CPGS,
            replicate_pairs=[("rep_a", "rep_b")],
            group_labels=labels,
            null_draws=50,
        )
    drift = random.normal(0, 0.08, len(CPGS))
    second = random.normal(0, 0.06, len(CPGS))
    moving, columns, labels, _ = _control_frame(random, drift=drift, times=5)
    for index, column in enumerate(columns):
        moving[column] = moving[column] + (index % 5 == 0) * second
    capped = control_subspace(
        moving,
        control_columns=columns,
        cpgs=CPGS,
        replicate_pairs=[("rep_a", "rep_b")],
        group_labels=labels,
        maximum_rank=1,
        null_draws=50,
    )
    assert capped.rank == 1


def test_control_subspace_guards_its_inputs() -> None:
    random = np.random.default_rng(227)
    drift = random.normal(0, 0.05, len(CPGS))
    frame, columns, labels, _ = _control_frame(random, drift=drift)
    common = {"cpgs": CPGS, "group_labels": labels, "null_draws": 10}
    with pytest.raises(ValueError, match="replicate_pairs are required"):
        control_subspace(frame, control_columns=columns, replicate_pairs=[], **common)
    pairs = [("rep_a", "rep_b")]
    with pytest.raises(ValueError, match="at least two control samples"):
        control_subspace(frame, control_columns=[], replicate_pairs=pairs, **common)
    with pytest.raises(ValueError, match="must be unique"):
        control_subspace(
            frame, control_columns=[*columns, columns[0]], replicate_pairs=pairs, **common
        )
    with pytest.raises(ValueError, match="not in the methylation frame"):
        control_subspace(frame, control_columns=["absent"], replicate_pairs=pairs, **common)
    with pytest.raises(ValueError, match="null_quantile"):
        control_subspace(
            frame,
            control_columns=columns,
            replicate_pairs=pairs,
            cpgs=CPGS,
            group_labels=labels,
            null_quantile=1.5,
        )
    with pytest.raises(ValueError, match="null_draws"):
        control_subspace(
            frame,
            control_columns=columns,
            replicate_pairs=pairs,
            cpgs=CPGS,
            group_labels=labels,
            null_draws=0,
        )
    with pytest.raises(ValueError, match="no group label"):
        control_subspace(
            frame,
            control_columns=columns,
            replicate_pairs=pairs,
            cpgs=CPGS,
            group_labels={columns[0]: "donor-0"},
            null_draws=10,
        )
    with pytest.raises(ValueError, match="no degrees of freedom"):
        control_subspace(
            frame,
            control_columns=columns[:1],
            replicate_pairs=pairs,
            cpgs=CPGS,
            group_labels=labels,
            null_draws=10,
        )


def test_held_out_controls_keep_an_orthogonal_treatment_effect() -> None:
    random = np.random.default_rng(229)
    clock = linear_clock()
    drift = random.normal(0, 0.05, len(CPGS))
    frame, columns, labels, _ = _control_frame(random, drift=drift, donors=4, times=4)
    # A treatment effect deliberately orthogonal to the drift must survive projection.
    weights = clock.weights(CPGS)
    effect = weights - drift * float(weights @ drift) / float(drift @ drift)
    # Negative multiple of the clock's own weights, so the clock falls.
    effect = -effect / np.linalg.norm(effect) * 0.05
    pairs = []
    for column in columns:
        treated = f"tx-{column}"
        frame[treated] = frame[column].to_numpy(dtype=np.float64) + effect
        pairs.append({"treated": treated, "control": column, "unit": labels[column]})
    held = decompose_contrasts_held_out_controls(
        clock,
        frame,
        pairs,
        control_columns=columns,
        cpgs=clock.cpgs,
        replicate_pairs=[("rep_a", "rep_b")],
        group_labels=labels,
        null_draws=25,
    )
    assert len(held) == len(pairs)
    report = summarize_subspace_contrasts(held, clock=clock.name, subspace="held out")
    # Almost all of the clock change is retained: the effect is orthogonal to the drift.
    assert abs(report.dedifferentiation_years_mean) < 0.25 * abs(report.total_years_mean)
    assert report.retained_years_mean < 0
    assert abs(report.retained_years_mean) > 0.75 * abs(report.total_years_mean)

    def predict(profiles: pd.DataFrame) -> pd.Series:
        return clock.predicted_age(profiles)

    callable_clock = CallableClock(name="wrapped", cpgs=tuple(clock.cpgs), predict=predict)
    with pytest.raises(TypeError, match="counterfactual=True"):
        decompose_contrasts_held_out_controls(
            callable_clock,
            frame,
            pairs,
            control_columns=columns,
            cpgs=clock.cpgs,
            replicate_pairs=[("rep_a", "rep_b")],
            group_labels=labels,
            null_draws=10,
        )
    with pytest.raises(ValueError, match="too few control samples"):
        decompose_contrasts_held_out_controls(
            clock,
            frame,
            pairs[:1],
            control_columns=columns[:2],
            cpgs=clock.cpgs,
            replicate_pairs=[("rep_a", "rep_b")],
            group_labels=labels,
            null_draws=10,
        )


def test_axis_agreement_predicts_the_attenuation_of_a_borrowed_axis() -> None:
    random = np.random.default_rng(307)
    origin = random.uniform(0.3, 0.7, len(CPGS))
    native_direction = random.normal(0, 0.05, len(CPGS))
    # A substitute that is 20 degrees away and 25% longer.
    perpendicular = random.normal(0, 0.05, len(CPGS))
    perpendicular -= (
        native_direction
        * float(perpendicular @ native_direction)
        / float(native_direction @ native_direction)
    )
    perpendicular *= np.linalg.norm(native_direction) / np.linalg.norm(perpendicular)
    angle = np.deg2rad(20.0)
    substitute_direction = 1.25 * (np.cos(angle) * native_direction + np.sin(angle) * perpendicular)
    frame = pd.DataFrame(
        {
            "fib": origin,
            "ipsc": origin + native_direction,
            "other_fib": origin,
            "other_ipsc": origin + substitute_direction,
        },
        index=list(CPGS),
    )
    clock = linear_clock()
    native = dedifferentiation_axis(
        frame, origin_columns=["fib"], target_columns=["ipsc"], cpgs=clock.cpgs, name="native"
    )
    substitute = dedifferentiation_axis(
        frame,
        origin_columns=["other_fib"],
        target_columns=["other_ipsc"],
        cpgs=clock.cpgs,
        name="substitute",
    )
    agreement = axis_agreement(native, substitute, clock=clock)
    assert agreement.shared_cpgs == len(clock.cpgs)
    assert agreement.cosine == pytest.approx(np.cos(angle), abs=1e-9)
    assert agreement.substitute_length == pytest.approx(1.25 * agreement.native_length, rel=1e-9)
    assert agreement.progress_attenuation == pytest.approx(np.cos(angle) / 1.25, rel=1e-9)

    # The factor is exactly what substituting the axis does to a pure-axis contrast.
    treated = pd.Series(origin + 0.3 * native_direction, index=list(CPGS))
    control = pd.Series(origin, index=list(CPGS))
    true_progress = decompose_contrast(
        clock, native, control=control, treated=treated, label="x", unit="u"
    ).axis_progress
    borrowed_progress = decompose_contrast(
        clock, substitute, control=control, treated=treated, label="x", unit="u"
    ).axis_progress
    assert borrowed_progress / true_progress == pytest.approx(
        agreement.progress_attenuation, rel=1e-9
    )
    assert agreement.clock_exposure_ratio is not None
    assert axis_agreement(native, substitute).clock_exposure_ratio is None

    short = dedifferentiation_axis(
        frame.iloc[:3], origin_columns=["fib"], target_columns=["ipsc"], cpgs=CPGS[:3]
    )
    with pytest.raises(ValueError, match="fewer than two CpGs"):
        axis_agreement(native, short.model_copy(update={"cpgs": ("zzz1", "zzz2", "zzz3")}))


def test_time_course_adapter_converts_signal_intensities(tmp_path, monkeypatch) -> None:
    import gzip
    import hashlib
    import io

    from rejuvenatekit.datasets import reprogramming as adapter

    body = (
        b"# comment one\n"
        b"# comment two\n"
        b"# comment three\n"
        b"\tGSM1\t\t\tGSM2\t\t\n"
        b"ID_REF\tUnmethylated\tMethylated\tPval\tUnmethylated\tMethylated\tPval\n"
        b"cg00000001\t900\t100\t0\t100\t800\t0\n"
        b"cg99999999\t500\t500\t0\t500\t500\t0\n"
        b"cg00000002\t0\t0\t0\tnull\tnull\t0\n"
    )
    payload = gzip.compress(body)
    series = adapter.ReprogrammingSeries(
        accession="GSETEST",
        url="https://example.invalid/s.gz",
        sha256=hashlib.sha256(payload).hexdigest(),
        description="test",
        layout="signal_intensities",
        header_rows=5,
        sample_titles=(("GSM1", "Day0"), ("GSM2", "Day28")),
    )
    monkeypatch.setitem(adapter.REPROGRAMMING_SERIES, "time_course", series)

    class FakeResponse(io.BytesIO):
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    monkeypatch.setattr(adapter, "urlopen", lambda *a, **k: FakeResponse(payload))
    target = tmp_path / "time_course.csv"
    adapter.download_reprogramming_methylation("time_course", ["cg00000001", "cg00000002"], target)
    frame = adapter.read_reprogramming_methylation(target)
    assert list(frame.columns) == ["Day0", "Day28"]
    assert list(frame.index) == ["cg00000001", "cg00000002"]
    # beta = methylated / (methylated + unmethylated + 100)
    assert frame.loc["cg00000001", "Day0"] == pytest.approx(100 / 1100, abs=1e-6)
    assert frame.loc["cg00000001", "Day28"] == pytest.approx(800 / 1000, abs=1e-6)
    # An all-zero probe still has the offset in the denominator; unreadable values are blank.
    assert frame.loc["cg00000002", "Day0"] == pytest.approx(0.0)
    assert np.isnan(frame.loc["cg00000002", "Day28"])


def test_pinned_time_course_series() -> None:
    from rejuvenatekit.datasets import REPROGRAMMING_SERIES

    series = REPROGRAMMING_SERIES["time_course"]
    assert series.accession == "GSE54848"
    assert series.layout == "signal_intensities"
    assert len(series.sha256) == 64
    assert len(series.sample_titles) == 30
    assert dict(series.sample_titles)["GSM1345997"] == "Day0_1"
    blood = REPROGRAMMING_SERIES["blood_reference"]
    assert blood.accession == "GSE35069"
    assert blood.accession_row is False
    assert blood.header_rows == 1
    assert len(blood.sample_titles) == 60
    assert [title for _, title in blood.sample_titles][:2] == ["WB_1", "WB_2"]


def test_composition_subspace_recovers_known_proportion_changes() -> None:
    random = np.random.default_rng(401)
    clock = linear_clock()
    types = ("alpha", "beta", "gamma")
    pure = {name: random.uniform(0.2, 0.8, len(CPGS)) for name in types}
    frame = pd.DataFrame(index=list(CPGS))
    references: dict[str, list[str]] = {}
    for name, profile in pure.items():
        columns = []
        for replicate in range(3):
            column = f"{name}_ref{replicate}"
            frame[column] = profile + random.normal(0, 0.002, len(CPGS))
            columns.append(column)
        references[name] = columns
    fit = composition_subspace(frame, references=references, cpgs=clock.cpgs, baseline="alpha")
    assert fit.baseline == "alpha"
    assert fit.cell_types == ("beta", "gamma")

    before = {"alpha": 0.5, "beta": 0.3, "gamma": 0.2}
    after = {"alpha": 0.2, "beta": 0.5, "gamma": 0.3}
    mixture = lambda weights: sum(  # noqa: E731
        share * pure[name] for name, share in weights.items()
    )
    contrast = decompose_contrast_subspace(
        clock,
        fit.subspace,
        control=pd.Series(mixture(before), index=list(CPGS)),
        treated=pd.Series(mixture(after), index=list(CPGS)),
        label="shift",
        unit="donor",
    )
    recovered = dict(fit.proportion_changes(contrast))
    assert set(recovered) == set(types)
    for name in types:
        assert recovered[name] == pytest.approx(after[name] - before[name], abs=0.02)
    # Proportions sum to one, so the changes must sum to zero.
    assert sum(recovered.values()) == pytest.approx(0.0, abs=1e-9)
    # A pure composition shift leaves nothing retained.
    assert abs(contrast.retained_years) < 0.05 * max(abs(contrast.total_years), 1e-9) + 0.05


def test_composition_subspace_separates_a_within_cell_effect() -> None:
    random = np.random.default_rng(409)
    clock = linear_clock()
    weights = clock.weights(CPGS)
    pure = {name: random.uniform(0.2, 0.8, len(CPGS)) for name in ("one", "two")}
    frame = pd.DataFrame(index=list(CPGS))
    references = {}
    for name, profile in pure.items():
        frame[f"{name}_a"] = profile + random.normal(0, 0.002, len(CPGS))
        frame[f"{name}_b"] = profile + random.normal(0, 0.002, len(CPGS))
        references[name] = [f"{name}_a", f"{name}_b"]
    fit = composition_subspace(frame, references=references, cpgs=clock.cpgs)
    matrix = fit.subspace.matrix(CPGS)
    orthogonal = weights - matrix @ np.linalg.solve(matrix.T @ matrix, matrix.T @ weights)
    control = 0.7 * pure["one"] + 0.3 * pure["two"]
    composition_shift = 0.4 * pure["one"] + 0.6 * pure["two"]
    effect = -0.3 * orthogonal / np.linalg.norm(orthogonal)
    contrast = decompose_contrast_subspace(
        clock,
        fit.subspace,
        control=pd.Series(control, index=list(CPGS)),
        treated=pd.Series(composition_shift + effect, index=list(CPGS)),
        label="both",
        unit="donor",
    )
    changes = dict(fit.proportion_changes(contrast))
    assert changes["two"] == pytest.approx(0.3, abs=0.02)
    assert changes["one"] == pytest.approx(-0.3, abs=0.02)
    # The within-cell effect lowers the clock and must land entirely in the retained part.
    expected = float(weights @ effect)
    assert contrast.retained_years < 0
    assert contrast.retained_years == pytest.approx(
        clock.predicted_age(pd.DataFrame({"x": control + effect}, index=list(CPGS))).iloc[0]
        - clock.predicted_age(pd.DataFrame({"x": control}, index=list(CPGS))).iloc[0],
        rel=0.2,
    )
    assert expected < 0


def test_composition_subspace_guards_its_inputs() -> None:
    random = np.random.default_rng(411)
    frame = pd.DataFrame(
        {name: random.uniform(0.2, 0.8, len(CPGS)) for name in ("a_1", "b_1")},
        index=list(CPGS),
    )
    with pytest.raises(ValueError, match="at least two cell types"):
        composition_subspace(frame, references={"a": ["a_1"]}, cpgs=CPGS)
    with pytest.raises(ValueError, match="baseline 'missing' is not among"):
        composition_subspace(
            frame, references={"a": ["a_1"], "b": ["b_1"]}, cpgs=CPGS, baseline="missing"
        )
    fit = composition_subspace(frame, references={"a": ["a_1"], "b": ["b_1"]}, cpgs=CPGS)
    with pytest.raises(ValueError, match="must not also be a direction"):
        fit.model_copy(update={"cell_types": ("a",)}).validate_fit()
    with pytest.raises(ValueError, match="one direction is required per"):
        fit.model_copy(update={"cell_types": ("b", "c")}).validate_fit()


def test_borrowed_axis_bias_is_exact_for_a_pure_axis_contrast() -> None:
    random = np.random.default_rng(503)
    clock = linear_clock(transform="horvath_anti_log")
    origin = random.uniform(0.3, 0.7, len(CPGS))
    native_direction = random.normal(0, 0.05, len(CPGS))
    other = random.normal(0, 0.05, len(CPGS))
    other -= native_direction * (
        float(other @ native_direction) / float(native_direction @ native_direction)
    )
    other *= np.linalg.norm(native_direction) / np.linalg.norm(other)
    substitute_direction = 1.1 * (0.9 * native_direction + np.sqrt(1 - 0.81) * other)
    frame = pd.DataFrame(
        {
            "fib": origin,
            "ipsc": origin + native_direction,
            "their_fib": origin,
            "their_ipsc": origin + substitute_direction,
        },
        index=list(CPGS),
    )
    native = dedifferentiation_axis(
        frame, origin_columns=["fib"], target_columns=["ipsc"], cpgs=clock.cpgs, name="native"
    )
    borrowed = dedifferentiation_axis(
        frame,
        origin_columns=["their_fib"],
        target_columns=["their_ipsc"],
        cpgs=clock.cpgs,
        name="borrowed",
    )
    agreement = axis_agreement(native, borrowed, clock=clock)

    progress = 0.25
    control = pd.Series(origin, index=list(CPGS))
    treated = pd.Series(origin + progress * native_direction, index=list(CPGS))
    weights = clock.weights(clock.cpgs)
    with_native = decompose_contrast(
        clock, native, control=control, treated=treated, label="x", unit="u"
    )
    with_borrowed = decompose_contrast(
        clock, borrowed, control=control, treated=treated, label="x", unit="u"
    )
    native_linear = with_native.axis_progress * float(weights @ native.restricted(clock.cpgs))
    borrowed_linear = with_borrowed.axis_progress * float(weights @ borrowed.restricted(clock.cpgs))
    control_linear = float(weights @ control.to_numpy(dtype=np.float64)) + clock.intercept
    bias = borrowed_axis_bias(
        agreement,
        estimated_attributable_linear=borrowed_linear,
        clock=clock,
        control_linear_predictor=control_linear,
    )
    # For a contrast that moves purely along the native axis the correction is exact.
    assert borrowed_linear / native_linear == pytest.approx(bias.scale, rel=1e-9)
    assert bias.corrected_attributable_linear == pytest.approx(native_linear, rel=1e-9)
    assert bias.bias_years is not None
    # The retained term absorbs whatever the attribution loses.
    assert bias.bias_years == pytest.approx(
        with_native.dedifferentiation_years - with_borrowed.dedifferentiation_years, abs=1e-6
    )
    without_years = borrowed_axis_bias(agreement, estimated_attributable_linear=borrowed_linear)
    assert without_years.bias_years is None
    with pytest.raises(ValueError, match="pass a clock to axis_agreement"):
        borrowed_axis_bias(
            axis_agreement(native, borrowed), estimated_attributable_linear=borrowed_linear
        )
    orthogonal = agreement.model_copy(update={"progress_attenuation": 0.0})
    with pytest.raises(ValueError, match="orthogonal"):
        borrowed_axis_bias(orthogonal, estimated_attributable_linear=borrowed_linear)
    no_exposure = agreement.model_copy(update={"clock_exposure_ratio": 0.0})
    with pytest.raises(ValueError, match="no clock exposure"):
        borrowed_axis_bias(no_exposure, estimated_attributable_linear=borrowed_linear)


def test_metadata_fetcher_parses_sample_characteristics(monkeypatch) -> None:
    import io

    from rejuvenatekit.datasets import reprogramming as adapter

    brief = (
        b"^SAMPLE = GSM1\n"
        b"!Sample_title = Sample1.Mouse.204529320080_R01C01\n"
        b"!Sample_characteristics_ch1 = genotype: WT\n"
        b"!Sample_characteristics_ch1 = condition: Control\n"
        b"!Sample_characteristics_ch1 = mouse strain: c57/B6\n"
        b"!Sample_characteristics_ch1 = malformed line without a colon\n"
        b"^SAMPLE = GSM2\n"
        b"!Sample_title = Sample2.Mouse.204529320080_R02C01\n"
        b"!Sample_characteristics_ch1 = genotype: 4F\n"
        b"!Sample_characteristics_ch1 = condition: Treated (+Dox)\n"
        b"^SAMPLE = GSM3\n"
        b"!Sample_title = a title with no chip position\n"
        b"!Sample_characteristics_ch1 = genotype: 4F\n"
    )

    class FakeResponse(io.BytesIO):
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    monkeypatch.setattr(adapter, "urlopen", lambda *a, **k: FakeResponse(brief))
    frame = adapter.download_reprogramming_metadata("mouse_in_vivo")
    assert list(frame["accession"]) == ["GSM1", "GSM2", "GSM3"]
    assert list(frame["genotype"]) == ["WT", "4F", "4F"]
    assert frame.loc[0, "mouse_strain"] == "c57/B6"
    # The matrix column comes from the chip position in the title, where there is one,
    # and falls back to the accession where the title carries none -- which is how a GEO
    # series matrix names its columns.
    assert frame.loc[0, "column"] == "X204529320080_R01C01"
    assert frame.loc[2, "column"] == "GSM3"
    assert "malformed line without a colon" not in frame.columns

    with pytest.raises(ValueError, match="unknown arm"):
        adapter.download_reprogramming_metadata("nowhere")

    monkeypatch.setattr(adapter, "urlopen", lambda *a, **k: FakeResponse(b"nothing here\n"))
    with pytest.raises(ValueError, match="no samples"):
        adapter.download_reprogramming_metadata("mouse_in_vivo")


def test_beta_adapter_accepts_quoted_probe_identifiers(tmp_path, monkeypatch) -> None:
    import gzip
    import hashlib
    import io

    from rejuvenatekit.datasets import reprogramming as adapter

    body = (
        b'"CGid","X1_R01C01","X1_R02C01"\n'
        b'"cg00000165",0.49,0.48\n'
        b'"cg99999999",0.10,0.20\n'
        b'"cg00001209",0.92,0.93\n'
    )
    payload = gzip.compress(body)
    series = adapter.ReprogrammingSeries(
        accession="GSETEST",
        url="https://example.invalid/b.csv.gz",
        sha256=hashlib.sha256(payload).hexdigest(),
        description="test",
    )
    monkeypatch.setitem(adapter.REPROGRAMMING_SERIES, "mouse_in_vivo", series)

    class FakeResponse(io.BytesIO):
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    monkeypatch.setattr(adapter, "urlopen", lambda *a, **k: FakeResponse(payload))
    target = tmp_path / "mouse.csv"
    adapter.download_reprogramming_methylation(
        "mouse_in_vivo", ["cg00000165", "cg00001209"], target
    )
    frame = adapter.read_reprogramming_methylation(target)
    assert list(frame.index) == ["cg00000165", "cg00001209"]
    assert list(frame.columns) == ["X1_R01C01", "X1_R02C01"]
    assert frame.loc["cg00001209", "X1_R02C01"] == pytest.approx(0.93)


def test_pinned_mouse_series() -> None:
    from rejuvenatekit.datasets import REPROGRAMMING_SERIES

    series = REPROGRAMMING_SERIES["mouse_in_vivo"]
    assert series.accession == "GSE190665"
    assert series.layout == "beta"
    assert re.fullmatch(r"[0-9a-f]{64}", series.sha256)


def test_series_matrix_adapter_finds_a_header_of_unknown_length(tmp_path, monkeypatch) -> None:
    """A GEO series matrix header runs to its ID_REF line, however long it is."""
    import gzip
    import io

    from rejuvenatekit.datasets import reprogramming as adapter

    body = (
        b'!Series_title\t"Something"\n'
        b'!Sample_geo_accession\t"GSM1"\t"GSM2"\n'
        b'!Sample_characteristics_ch1\t"age (y): 40"\t"age (y): 80"\n'
        b"!series_matrix_table_begin\n"
        b'"ID_REF"\t"GSM1"\t"GSM2"\n'
        b'"cg00000001"\t0.1\t0.2\n'
        b'"cg00000002"\t0.3\t0.4\n'
        b'"cg00000003"\tnull\t0.5\n'
        b'"cg00000004"\t0.6\t0.7\n'
        b"!series_matrix_table_end\n"
    )

    class FakeResponse(io.BytesIO):
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    compressed = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb") as handle:
        handle.write(body)
    payload = compressed.getvalue()
    monkeypatch.setattr(adapter, "urlopen", lambda *a, **k: FakeResponse(payload))
    destination = tmp_path / "filtered.csv"
    adapter.download_reprogramming_methylation(
        "age_reference",
        ["cg00000001", "cg00000003", "cg00000004"],
        destination,
        verify_checksum=False,
    )
    frame = adapter.read_reprogramming_methylation(destination)
    # The header's own length is not pinned, the columns are the accessions, and the
    # probe with a missing value is dropped rather than carried as a gap.
    assert list(frame.columns) == ["GSM1", "GSM2"]
    assert list(frame.index) == ["cg00000001", "cg00000004"]
    assert frame.loc["cg00000004", "GSM2"] == pytest.approx(0.7)


def test_confounder_sensitivity_predicts_how_a_hidden_direction_would_split() -> None:
    """The predicted split must match what decomposing such a contrast actually does."""
    from rejuvenatekit.reprogramming import confounder_sensitivity

    random = np.random.default_rng(811)
    cpgs = [f"cg{index:08d}" for index in range(120)]
    origin = random.uniform(0.3, 0.7, len(cpgs))
    axis = random.normal(0, 0.05, len(cpgs))
    # A confounder deliberately correlated with the axis, so it cannot simply pass through.
    confounder = 0.4 * axis + 0.6 * random.normal(0, 0.05, len(cpgs))
    frame = pd.DataFrame(
        {
            "origin": origin,
            "target": origin + axis,
            "control": origin + random.normal(0, 0.002, len(cpgs)),
        },
        index=cpgs,
    )
    clock = LinearClock(
        name="clock",
        coefficients=tuple(zip(cpgs, random.normal(0, 0.3, len(cpgs)), strict=True)),
        intercept=0.0,
    )
    subspace = identity_subspace(
        frame,
        directions=[{"name": "axis", "origin": ["origin"], "target": ["target"]}],
        cpgs=cpgs,
        name="axis only",
    )
    sensitivity = confounder_sensitivity(
        clock,
        subspace,
        pd.Series(confounder, index=cpgs),
        name="hidden direction",
        reference_profile=frame["control"],
    )
    assert sensitivity.shared_cpgs == len(cpgs)
    assert sensitivity.identity_share + sensitivity.retained_share == pytest.approx(1.0)
    assert abs(dict(sensitivity.cosines)["axis"]) > 0.2

    # Decompose a contrast that is nothing but one unit of the confounder, and check the
    # prediction against it. The split is a property of the geometry, so it must be exact.
    contrast = decompose_contrast_subspace(
        clock,
        subspace,
        control=frame["control"],
        treated=frame["control"] + pd.Series(confounder, index=cpgs),
        label="one",
        unit="one",
    )
    assert contrast.retained_years == pytest.approx(sensitivity.retained_years_per_unit, abs=1e-9)
    assert contrast.identity_years == pytest.approx(sensitivity.identity_years_per_unit, abs=1e-9)
    # Scaling the confounder scales the years but not the shares, which is what makes the
    # shares usable before an experiment, when the size of the confounder is unknown.
    doubled = confounder_sensitivity(
        clock, subspace, pd.Series(2.0 * confounder, index=cpgs), name="twice"
    )
    assert doubled.retained_share == pytest.approx(sensitivity.retained_share)
    assert doubled.linear_effect == pytest.approx(2.0 * sensitivity.linear_effect)


def test_confounder_sensitivity_passes_an_orthogonal_direction_straight_through() -> None:
    from rejuvenatekit.reprogramming import confounder_sensitivity

    random = np.random.default_rng(821)
    cpgs = [f"cg{index:08d}" for index in range(80)]
    origin = random.uniform(0.3, 0.7, len(cpgs))
    axis = random.normal(0, 0.05, len(cpgs))
    other = random.normal(0, 0.05, len(cpgs))
    orthogonal = other - axis * float(other @ axis) / float(axis @ axis)
    frame = pd.DataFrame({"origin": origin, "target": origin + axis}, index=cpgs)
    clock = LinearClock(
        name="clock",
        coefficients=tuple(zip(cpgs, random.normal(0, 0.3, len(cpgs)), strict=True)),
        intercept=0.0,
    )
    subspace = identity_subspace(
        frame,
        directions=[{"name": "axis", "origin": ["origin"], "target": ["target"]}],
        cpgs=cpgs,
        name="axis only",
    )
    sensitivity = confounder_sensitivity(
        clock, subspace, pd.Series(orthogonal, index=cpgs), name="orthogonal"
    )
    # This is the case the documentation's claim is true in, and only this case.
    assert sensitivity.retained_share == pytest.approx(1.0)
    assert not sensitivity.absorbed_by_the_subspace
    with pytest.raises(ValueError, match="nothing to split"):
        confounder_sensitivity(
            clock, subspace, pd.Series(np.zeros(len(cpgs)), index=cpgs), name="nothing"
        )
    with pytest.raises(ValueError, match="shares must sum to one"):
        sensitivity.model_copy(update={"identity_share": 0.4}).validate_shares()


def dose_contrasts(
    slope: float, *, offset: float = 0.0, comparator_slope: float = 0.0, seed: int = 404
) -> tuple[list[object], dict[str, float], dict[str, str], dict[str, str]]:
    """Contrasts whose retained years follow a known slope per day of induction."""
    from rejuvenatekit.reprogramming import ReprogrammingContrast

    random = np.random.default_rng(seed)
    contrasts, durations, donors, arms = [], {}, {}, {}
    for donor_index, donor in enumerate(("D1", "D2", "D3")):
        for day in (10.0, 13.0, 15.0, 17.0):
            for arm, arm_slope in (("treated", slope), ("failed", comparator_slope)):
                for replicate in range(2):
                    unit = f"{donor}_{day:.0f}_{arm}_{replicate}"
                    retained = (
                        arm_slope * (day - 13.75)
                        + (offset if arm == "treated" else 0.0)
                        + 2.0 * donor_index
                        + random.normal(0, 0.4)
                    )
                    contrasts.append(
                        ReprogrammingContrast(
                            label=unit,
                            unit=unit,
                            control_age=50.0,
                            treated_age=50.0 + retained,
                            total_years=retained,
                            axis_progress=0.0,
                            dedifferentiation_years=0.0,
                            retained_years=retained,
                            shared_cpgs=100,
                        )
                    )
                    durations[unit] = day
                    donors[unit] = donor
                    arms[unit] = arm
    return contrasts, durations, donors, arms


def test_dose_response_recovers_a_planted_slope_within_donors() -> None:
    """Donor offsets must not leak into the slope, and the interaction must be found."""
    from rejuvenatekit.reprogramming import dose_response

    contrasts, durations, donors, arms = dose_contrasts(-1.2, offset=-5.0)
    result = dose_response(contrasts, durations=durations, donors=donors, arms=arms, name="planted")
    assert result.contrasts == 48
    assert result.treated_slope == pytest.approx(-1.2, abs=0.15)
    assert result.comparator_slope == pytest.approx(0.0, abs=0.15)
    assert result.interaction == pytest.approx(-1.2, abs=0.2)
    assert result.offset == pytest.approx(-5.0, abs=0.3)
    assert result.shows_a_dose_response
    assert result.treated_slope_p_value < 0.001
    interaction_p = result.interaction_p_value
    assert interaction_p is not None and interaction_p < 0.001


def test_dose_response_reports_a_protocol_offset_as_no_dose_response() -> None:
    """A flat shift in both arms is the protocol, not the intervention, and must read so."""
    from rejuvenatekit.reprogramming import dose_response

    # Both arms carry the same offset and neither has a slope: the signature of a burden
    # the protocol imposes regardless of whether the intervention took hold.
    contrasts, durations, donors, arms = dose_contrasts(0.0, offset=-6.0, seed=77)
    result = dose_response(contrasts, durations=durations, donors=donors, arms=arms)
    assert not result.shows_a_dose_response
    assert result.treated_slope == pytest.approx(0.0, abs=0.2)
    assert result.offset == pytest.approx(-6.0, abs=0.3)

    # The design question a null answer raises: could it have seen a real slope?
    days = [10.0, 13.0, 15.0, 17.0]
    needed = result.samples_per_cell(1.0, durations=days)
    assert needed >= 1
    # A study with twenty times the residual spread needs more samples for the same slope;
    # the requirement grows with the square of the spread, so this is a wide margin.
    noisier = result.model_copy(update={"residual_sd": result.residual_sd * 20.0})
    assert noisier.samples_per_cell(1.0, durations=days) > needed
    # A slope ten times larger is cheaper to resolve than one ten times smaller.
    assert noisier.samples_per_cell(10.0, durations=days) < noisier.samples_per_cell(
        0.1, durations=days
    )
    # Spreading the durations wider resolves the same slope with fewer samples.
    assert noisier.samples_per_cell(1.0, durations=[5.0, 13.0, 21.0]) < noisier.samples_per_cell(
        1.0, durations=[12.0, 13.0, 14.0]
    )


def test_dose_response_guards_its_inputs() -> None:
    from rejuvenatekit.reprogramming import dose_response

    contrasts, durations, donors, arms = dose_contrasts(-1.0)
    with pytest.raises(ValueError, match="at least four contrasts"):
        dose_response(contrasts[:3], durations=durations, donors=donors, arms=arms)
    with pytest.raises(ValueError, match="no duration or donor"):
        dose_response(contrasts, durations={}, donors=donors, arms=arms)
    flat = dict.fromkeys(durations, 12.0)
    with pytest.raises(ValueError, match="must not all be equal"):
        dose_response(contrasts, durations=flat, donors=donors, arms=arms)
    with pytest.raises(ValueError, match="no contrast belongs"):
        dose_response(
            contrasts, durations=durations, donors=donors, arms=arms, treated_arm="absent"
        )
    single = dose_response(contrasts, durations=durations, donors=donors)
    assert single.comparator_slope is None
    assert single.interaction_p_value is None
    with pytest.raises(ValueError, match="slope of zero"):
        single.samples_per_cell(0.0, durations=[10.0, 13.0, 15.0])
    with pytest.raises(ValueError, match="at least three durations"):
        single.samples_per_cell(1.0, durations=[10.0, 13.0])


def test_variance_components_separate_clock_noise_from_biology() -> None:
    """Replicate pairs must recover a planted technical spread and leave biology behind."""
    from rejuvenatekit.reprogramming import ReprogrammingContrast, retained_variance_components

    random = np.random.default_rng(515)
    technical, biological = 3.0, 4.0
    contrasts, pairs = [], []
    for index in range(400):
        # Both members of a pair share the biological draw and differ only in clock noise.
        shared = random.normal(0, biological)
        units = []
        for replicate in range(2):
            unit = f"sample{index}_run{replicate}"
            retained = shared + random.normal(0, technical)
            contrasts.append(
                ReprogrammingContrast(
                    label=unit,
                    unit=unit,
                    control_age=50.0,
                    treated_age=50.0 + retained,
                    total_years=retained,
                    axis_progress=0.0,
                    dedifferentiation_years=0.0,
                    retained_years=retained,
                    shared_cpgs=100,
                )
            )
            units.append(unit)
        pairs.append((units[0], units[1]))
    total = float(np.sqrt(technical**2 + biological**2))
    components = retained_variance_components(
        contrasts, replicate_pairs=pairs, total_sd=total, name="planted"
    )
    assert components.pairs == 400
    assert components.technical_sd == pytest.approx(technical, rel=0.1)
    assert components.biological_sd == pytest.approx(biological, rel=0.2)
    assert components.technical_share == pytest.approx(technical**2 / total**2, rel=0.2)
    assert not components.dominated_by_clock_noise
    # Averaging arrays shrinks only the technical half, towards the biological floor.
    assert components.effective_sd(1) == pytest.approx(total, rel=0.05)
    assert components.effective_sd(10_000) == pytest.approx(components.biological_sd, rel=0.05)
    assert components.effective_sd(4) < components.effective_sd(2) < components.effective_sd(1)


def test_variance_components_show_replication_does_not_pay_for_itself() -> None:
    """Averaging r arrays costs r arrays, so the array budget must not fall with r."""
    from rejuvenatekit.reprogramming import VarianceComponents

    # A design whose spread is entirely the clock, which is the best case for replication.
    components = VarianceComponents(name="all clock", pairs=20, total_sd=12.0, technical_sd=12.0)
    assert components.dominated_by_clock_noise
    assert components.biological_sd == pytest.approx(0.0, abs=1e-9)
    days = [10.0, 13.0, 15.0, 17.0]
    budgets = [components.arrays_per_donor(1.0, durations=days, replicates=r) for r in (1, 2, 4, 8)]
    # The 1/sqrt(r) gain in spread is exactly cancelled by the r-fold price in arrays, and
    # the regression loses degrees of freedom on top, so heavy replication is a net loss.
    assert min(budgets) == budgets[0]
    assert budgets[-1] > budgets[0]

    # Per-array precision is the lever instead, and the requirement scales with its square.
    halved = components.model_copy(update={"total_sd": 6.0, "technical_sd": 6.0})
    assert (
        halved.arrays_per_donor(1.0, durations=days)
        < components.arrays_per_donor(1.0, durations=days) / 3
    )


def test_variance_components_guard_their_inputs() -> None:
    from rejuvenatekit.reprogramming import ReprogrammingContrast, retained_variance_components

    def contrast(unit: str, years: float) -> ReprogrammingContrast:
        return ReprogrammingContrast(
            label=unit,
            unit=unit,
            control_age=50.0,
            treated_age=50.0 + years,
            total_years=years,
            axis_progress=0.0,
            dedifferentiation_years=0.0,
            retained_years=years,
            shared_cpgs=100,
        )

    items = [contrast("a", 1.0), contrast("b", 2.0), contrast("c", 3.0), contrast("d", 5.0)]
    with pytest.raises(ValueError, match="two replicate pairs"):
        retained_variance_components(items, replicate_pairs=[("a", "b")], total_sd=4.0)
    with pytest.raises(ValueError, match="must be positive"):
        retained_variance_components(items, replicate_pairs=[("a", "b"), ("c", "d")], total_sd=0.0)
    with pytest.raises(ValueError, match="no contrast for the replicate pair"):
        retained_variance_components(
            items, replicate_pairs=[("a", "b"), ("c", "missing")], total_sd=4.0
        )
    with pytest.raises(ValueError, match="two different contrasts"):
        retained_variance_components(items, replicate_pairs=[("a", "b"), ("c", "c")], total_sd=4.0)
    good = retained_variance_components(
        items, replicate_pairs=[("a", "b"), ("c", "d")], total_sd=4.0
    )
    with pytest.raises(ValueError, match="at least one"):
        good.effective_sd(0)
    with pytest.raises(ValueError, match="slope of zero"):
        good.arrays_per_donor(0.0, durations=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="at least three durations"):
        good.arrays_per_donor(1.0, durations=[1.0, 2.0])
    with pytest.raises(ValueError, match="must not all be equal"):
        good.arrays_per_donor(1.0, durations=[2.0, 2.0, 2.0])


def test_contrast_precision_ranks_clocks_by_what_a_study_needs() -> None:
    """A worse age predictor can be the better instrument, and the ratio must say so."""
    from rejuvenatekit.reprogramming import ContrastPrecision, contrast_precision

    random = np.random.default_rng(99)

    # Two clocks measuring the same material twice. The first is noisier per array but
    # steeper against age; the second is quieter but shallower.
    def contrasts_for(noise: float, seed: int) -> tuple[list[object], list[tuple[str, str]]]:
        from rejuvenatekit.reprogramming import ReprogrammingContrast

        draw = np.random.default_rng(seed)
        items, pairs = [], []
        for index in range(60):
            shared = random.normal(0, 1.0)
            units = []
            for replicate in range(2):
                unit = f"{seed}_sample{index}_run{replicate}"
                value = shared + draw.normal(0, noise)
                items.append(
                    ReprogrammingContrast(
                        label=unit,
                        unit=unit,
                        control_age=50.0,
                        treated_age=50.0 + value,
                        total_years=value,
                        axis_progress=0.0,
                        dedifferentiation_years=0.0,
                        retained_years=value,
                        shared_cpgs=100,
                    )
                )
                units.append(unit)
            pairs.append((units[0], units[1]))
        return items, pairs

    loud, loud_pairs = contrasts_for(12.0, 1)
    quiet, quiet_pairs = contrasts_for(4.0, 2)
    predictor = contrast_precision(
        loud, replicate_pairs=loud_pairs, slope=0.8, probes=350, clock="good predictor"
    )
    instrument = contrast_precision(
        quiet, replicate_pairs=quiet_pairs, slope=0.6, probes=18_000, clock="good instrument"
    )
    assert predictor.technical_sd > instrument.technical_sd
    assert predictor.slope > instrument.slope
    # The steeper slope does not save it: precision is noise over slope.
    assert instrument.precision < predictor.precision
    # And the array requirement scales with the square of precision.
    ratio = predictor.arrays_relative_to(instrument)
    assert ratio == pytest.approx((predictor.precision / instrument.precision) ** 2)
    assert ratio > 3.0
    assert instrument.arrays_relative_to(predictor) == pytest.approx(1.0 / ratio)

    with pytest.raises(ValueError, match="zero slope"):
        ContrastPrecision(
            name="dead", clock="c", probes=10, pairs=5, technical_sd=1.0, slope=0.0
        ).validate_slope()
