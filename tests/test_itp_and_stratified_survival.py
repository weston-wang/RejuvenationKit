from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rejuvenatekit.datasets import itp
from rejuvenatekit.survival import (
    compare_survival_to_control_stratified,
    log_rank_components,
    restricted_mean_survival,
)

pytest.importorskip("openpyxl")


def write_itp_fixture(path: Path, *, legacy_columns: bool) -> None:
    columns = {
        "population": ["UM-HET3"] * 4,
        "cohort": ["C2011"] * 4,
        "site": ["TJL", "TJL", "UM", "UM"],
        "sex": ["f", "m", "F", "m"],
        "id": ["a1", "a2", "a3", "a4"],
        "group": ["Control", "Met", "Control", "Met"],
        "dose": [0, 1000, 0, 1000],
        "age_initiation": [None, 9, None, 9],
        "status": ["dead", "removed", "dead", "dead"],
        "dead": [1, 0, 1, 1],
        "age": [800, 300, 900, 950],
    }
    frame = pd.DataFrame(columns)
    if legacy_columns:
        frame = frame.rename(
            columns={"dose": "Rx(ppm)", "age_initiation": "age_initiation(mo)", "age": "age(days)"}
        )
    frame.to_excel(path, index=False)


@pytest.mark.parametrize("legacy_columns", [False, True])
def test_read_itp_lifespan_normalizes_both_column_layouts(
    tmp_path: Path, legacy_columns: bool
) -> None:
    path = tmp_path / "itp.xlsx"
    write_itp_fixture(path, legacy_columns=legacy_columns)
    frame = itp.read_itp_lifespan(path)
    assert list(frame.columns) == [
        "cohort",
        "site",
        "sex",
        "mouse_id",
        "group",
        "dose",
        "age_initiation_months",
        "died",
        "age_days",
    ]
    assert frame["sex"].tolist() == ["f", "m", "f", "m"]
    assert frame["died"].tolist() == [True, False, True, True]
    assert frame["age_days"].tolist() == [800.0, 300.0, 900.0, 950.0]


def test_read_itp_lifespan_rejects_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "itp.xlsx"
    pd.DataFrame({"cohort": ["C"]}).to_excel(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        itp.read_itp_lifespan(path)


def test_download_rejects_unknown_cohort_and_checksum_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown ITP cohort"):
        itp.download_itp_lifespan("C1999", tmp_path / "x.xlsx")
    cached = tmp_path / "C2011.xlsx"
    cached.write_bytes(b"not the pinned file")
    with pytest.raises(ValueError, match="does not match pinned"):
        itp.download_itp_lifespan("C2011", cached)


def two_site_frame(seed: int = 0) -> pd.DataFrame:
    random = np.random.default_rng(seed)
    rows = []
    for site, shift in (("TJL", 0.0), ("UM", 150.0)):
        for group, scale in (("Control", 800.0), ("A", 900.0), ("B", 800.0)):
            lifetimes = random.weibull(2, 60) * scale + shift
            censor = random.uniform(500, 2000, 60)
            rows.extend(
                {"site": site, "group": group, "time": min(t, c), "died": t <= c}
                for t, c in zip(lifetimes, censor, strict=True)
            )
    return pd.DataFrame(rows)


def test_stratified_rmst_is_inverse_variance_combination_of_site_contrasts() -> None:
    frame = two_site_frame()
    report = compare_survival_to_control_stratified(
        frame,
        time_column="time",
        event_column="died",
        group_column="group",
        control_label="Control",
        strata_column="site",
        horizon=900.0,
    )
    contrast = next(item for item in report.contrasts if item.label == "A - Control")
    differences, precisions = [], []
    for site in ("TJL", "UM"):
        cell = frame[frame.site == site]
        a = restricted_mean_survival(
            cell[cell.group == "A"].time, cell[cell.group == "A"].died, 900.0
        )
        c = restricted_mean_survival(
            cell[cell.group == "Control"].time, cell[cell.group == "Control"].died, 900.0
        )
        differences.append(a[0] - c[0])
        precisions.append(1 / (a[1] ** 2 + c[1] ** 2))
    expected = np.average(differences, weights=precisions)
    assert contrast.estimate == pytest.approx(expected, rel=1e-12)
    assert contrast.standard_error == pytest.approx(1 / np.sqrt(sum(precisions)), rel=1e-12)
    assert contrast.adjusted_p_value is not None
    assert contrast.log_rank_p_value is not None


def test_stratified_log_rank_matches_statsmodels_survdiff() -> None:
    survfunc = pytest.importorskip("statsmodels.duration.survfunc")
    frame = two_site_frame(1)
    subset = frame[frame.group.isin(["A", "Control"])]
    observed_minus_expected = variance = 0.0
    for site in ("TJL", "UM"):
        cell = subset[subset.site == site]
        u, v = log_rank_components(cell.time, cell.died, (cell.group == "A").to_numpy())
        observed_minus_expected += u
        variance += v
    chi_square, _ = survfunc.survdiff(
        subset.time.to_numpy(),
        subset.died.astype(int).to_numpy(),
        (subset.group == "A").astype(int).to_numpy(),
        strata=subset.site.to_numpy(),
    )
    assert observed_minus_expected**2 / variance == pytest.approx(chi_square, rel=1e-10)


def test_stratified_comparison_validates_inputs() -> None:
    frame = two_site_frame()
    kwargs = {
        "time_column": "time",
        "event_column": "died",
        "group_column": "group",
        "horizon": 900.0,
    }
    with pytest.raises(ValueError, match="missing columns"):
        compare_survival_to_control_stratified(
            frame, control_label="Control", strata_column="cage", **kwargs
        )
    with pytest.raises(ValueError, match="not found"):
        compare_survival_to_control_stratified(frame, control_label="Placebo", **kwargs)
    with pytest.raises(ValueError, match="at least one"):
        compare_survival_to_control_stratified(
            frame[frame.group == "Control"], control_label="Control", **kwargs
        )
    with pytest.raises(ValueError, match="group indicator"):
        log_rank_components([1.0, 2.0], [True, True], [True])


def caged_frame(random: np.random.Generator, frailty_sd: float, cages: int) -> pd.DataFrame:
    rows = []
    for group, scale in (("A", 1000.0), ("Control", 900.0)):
        for site in ("s1", "s2"):
            for cage in range(cages):
                shared = np.exp(random.normal(0, frailty_sd))
                rows.extend(
                    {
                        "group": group,
                        "site": site,
                        "cage": f"{group}-{site}-{cage}",
                        "time": lifetime,
                        "died": True,
                    }
                    for lifetime in random.weibull(2, 4) * scale * shared
                )
    return pd.DataFrame(rows)


def test_cage_clustering_restores_coverage_under_cage_effects() -> None:
    random = np.random.default_rng(7)
    grid = np.linspace(0, 900, 4001)
    shared = np.exp(random.normal(0, 0.3, 800))

    def rmst(scale: float) -> float:
        return float(
            np.mean([np.trapezoid(np.exp(-((grid / (scale * f)) ** 2)), grid) for f in shared])
        )

    truth = rmst(1000.0) - rmst(900.0)
    kwargs = {
        "time_column": "time",
        "event_column": "died",
        "group_column": "group",
        "control_label": "Control",
        "strata_column": "site",
        "horizon": 900.0,
    }
    animal = clustered = 0
    replicates = 120
    for replicate in range(replicates):
        frame = caged_frame(random, 0.3, 4)
        naive = compare_survival_to_control_stratified(frame, **kwargs).contrasts[0]
        caged = compare_survival_to_control_stratified(
            frame, cluster_column="cage", bootstrap_samples=200, random_seed=replicate, **kwargs
        ).contrasts[0]
        animal += naive.confidence_interval[0] <= truth <= naive.confidence_interval[1]
        clustered += caged.confidence_interval[0] <= truth <= caged.confidence_interval[1]
        assert caged.degrees_of_freedom < naive.degrees_of_freedom
    assert clustered / replicates > 0.9
    assert clustered > animal


def test_cage_clustering_needs_two_cages_per_cell() -> None:
    frame = caged_frame(np.random.default_rng(8), 0.0, 1)
    with pytest.raises(ValueError, match="fewer than two clusters"):
        compare_survival_to_control_stratified(
            frame,
            time_column="time",
            event_column="died",
            group_column="group",
            control_label="Control",
            strata_column="site",
            cluster_column="cage",
            horizon=900.0,
        )
