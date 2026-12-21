"""Regenerate every table in the RejuvenateKit methods note.

Usage::

    python paper/reproduce.py                 # full simulations (several minutes)
    python paper/reproduce.py --quick         # smoke test with few replicates
    python paper/reproduce.py --gse131754 PATH  # also rerun the public reanalysis

Each table is written as CSV to ``--output`` (default ``paper/results``) and
printed. Seeds are fixed, so a full run reproduces the note's numbers exactly.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from rejuvenatekit import (
    FusionConfig,
    Modality,
    ModalityEstimate,
    PrecisionWeightedFusion,
    RandomEffectsInterval,
    age_acceleration,
    simulate_trial_level_precision,
)
from rejuvenatekit._small_sample import variance_corrected, welch_critical_values
from rejuvenatekit.design_graph import CohortAllocation, DesignGraph, interaction_contrast
from rejuvenatekit.detection import _leave_one_out_scores, _regularized_covariance
from rejuvenatekit.genomics.concordance import InterventionContrast, intervention_concordance
from rejuvenatekit.survival import (
    SurvivalContrast,
    compare_survival_to_control,
    compare_survival_to_control_stratified,
    restricted_mean_survival,
)


def detector_calibration(replicates: int) -> pd.DataFrame:
    """Table 1: held-out false-alarm rate of in-sample vs leave-one-out thresholds."""
    random = np.random.default_rng(101)
    rows = []
    for reference, channels in ((20, 2), (20, 4), (20, 8), (50, 10), (517, 4)):
        rates: dict[str, list[float]] = {"in_sample": [], "leave_one_out": []}
        for _ in range(replicates):
            data = random.standard_normal((reference, channels))
            covariance = _regularized_covariance(data, shrinkage=0.2, ridge=1e-9)
            inverse = np.linalg.inv(covariance)
            centered = data - data.mean(axis=0)
            in_sample = np.einsum("ij,jk,ik->i", centered, inverse, centered)
            loo = _leave_one_out_scores(data, shrinkage=0.2, ridge=1e-9)
            held_out = random.standard_normal((200, channels)) - data.mean(axis=0)
            scores = np.einsum("ij,jk,ik->i", held_out, inverse, held_out)
            for name, reference_scores in (("in_sample", in_sample), ("leave_one_out", loo)):
                threshold = np.quantile(reference_scores, 0.95, method="higher")
                rates[name].append(float(np.mean(scores > threshold)))
        rows.append(
            {
                "reference_subjects": reference,
                "channels": channels,
                "in_sample_false_alarm": np.mean(rates["in_sample"]),
                "leave_one_out_false_alarm": np.mean(rates["leave_one_out"]),
            }
        )
    return pd.DataFrame(rows)


def fusion_coverage(replicates: int) -> pd.DataFrame:
    """Table 2: 95% coverage of random-effects fusion with few modalities."""
    random = np.random.default_rng(202)
    modalities = (
        Modality.METHYLATION,
        Modality.TRANSCRIPTOMICS,
        Modality.PROTEOMICS,
        Modality.CLINICAL,
    )
    wald = PrecisionWeightedFusion(FusionConfig(random_effects_interval=RandomEffectsInterval.WALD))
    hartung_knapp = PrecisionWeightedFusion()
    rows = []
    for count in (2, 3, 4):
        for heterogeneity in (0.0, 0.5, 1.0):
            covered = {"wald": 0, "hartung_knapp": 0}
            for _ in range(replicates):
                errors = random.uniform(0.2, 0.6, count)
                values = random.normal(0.0, heterogeneity, count) + random.normal(0.0, errors)
                estimates = tuple(
                    ModalityEstimate(
                        modality=m, estimate=float(v), standard_error=float(e), target="t"
                    )
                    for m, v, e in zip(modalities, values, errors, strict=False)
                )
                for name, fusion in (("wald", wald), ("hartung_knapp", hartung_knapp)):
                    low, high = fusion.fuse(estimates).confidence_interval
                    covered[name] += low <= 0 <= high
            rows.append(
                {
                    "modalities": count,
                    "between_modality_sd": heterogeneity,
                    "dersimonian_laird_wald": covered["wald"] / replicates,
                    "hartung_knapp": covered["hartung_knapp"] / replicates,
                }
            )
    return pd.DataFrame(rows)


def small_sample_intervals(replicates: int) -> pd.DataFrame:
    """Table 3: coverage of percentile vs corrected Welch t bootstrap intervals."""
    random = np.random.default_rng(303)
    rows = []
    for per_arm in (3, 8, 20):
        percentile = corrected = 0
        for _ in range(replicates):
            treated = random.standard_normal(per_arm)
            control = random.standard_normal(per_arm)
            indices_t = random.integers(0, per_arm, (1_000, per_arm))
            indices_c = random.integers(0, per_arm, (1_000, per_arm))
            raw = treated[indices_t].mean(axis=1) - control[indices_c].mean(axis=1)
            low, high = np.quantile(raw, [0.025, 0.975])
            percentile += low <= 0 <= high
            t_c, c_c = variance_corrected(treated), variance_corrected(control)
            boot = t_c[indices_t].mean(axis=1) - c_c[indices_c].mean(axis=1)
            critical = welch_critical_values(t_c[None, :], c_c[None, :], 0.95)[0]
            estimate = treated.mean() - control.mean()
            corrected += abs(estimate) <= critical * boot.std(ddof=1)
        rows.append(
            {
                "subjects_per_arm": per_arm,
                "percentile_bootstrap": percentile / replicates,
                "corrected_welch_t": corrected / replicates,
            }
        )
    return pd.DataFrame(rows)


def shared_control_concordance(replicates: int) -> pd.DataFrame:
    """Table 4: naive vs corrected concordance when two arms share controls."""
    rows = []
    for true_correlation, signal_sd in ((0.0, 0.3), (0.6, 0.3), (-0.4, 0.3), (0.0, 0.0)):
        naive: list[float] = []
        corrected: list[float] = []
        rejections = 0
        for replicate in range(replicates):
            random = np.random.default_rng(400 + replicate)
            effects = random.multivariate_normal(
                [0, 0],
                np.array([[1, true_correlation], [true_correlation, 1]]) * signal_sd**2,
                2_000,
            )
            columns, groups, strata, data = [], [], [], []
            for stratum in ("s1", "s2"):
                baseline = random.normal(5, 1, 2_000)
                for group, shift in (("A", effects[:, 0]), ("B", effects[:, 1]), ("C", 0.0)):
                    for index in range(3):
                        data.append(baseline + shift + random.normal(0, 0.5, 2_000))
                        columns.append(f"{group}{stratum}{index}")
                        groups.append(group)
                        strata.append(stratum)
            result = intervention_concordance(
                pd.DataFrame(np.asarray(data).T, columns=columns),
                pd.DataFrame({"group": groups, "stratum": strata}, index=columns),
                InterventionContrast(treated_group="A", control_group="C"),
                InterventionContrast(treated_group="B", control_group="C"),
                permutations=99,
                random_seed=replicate,
            )
            naive.append(result.naive_correlation)
            if result.corrected_correlation is not None:
                corrected.append(result.corrected_correlation)
            rejections += result.permutation_p_value <= 0.05
        rows.append(
            {
                "true_correlation": true_correlation if signal_sd > 0 else float("nan"),
                "signal_sd": signal_sd,
                "mean_naive": np.mean(naive),
                "mean_corrected": np.mean(corrected) if corrected else float("nan"),
                "rejection_rate": rejections / replicates,
            }
        )
    return pd.DataFrame(rows)


def age_acceleration_leakage(replicates: int) -> pd.DataFrame:
    """Table 5: bias of all-sample vs reference-only age acceleration."""
    random = np.random.default_rng(505)

    def pooled_residual(frame: pd.DataFrame) -> pd.Series:
        slope, intercept = np.polyfit(frame["age"], frame["clock"], 1)
        return frame["clock"] - (intercept + slope * frame["age"])

    designs: dict[str, Callable[[], tuple[pd.DataFrame, list[str], pd.Series, pd.Series]]] = {}

    def pre_post() -> tuple[pd.DataFrame, list[str], pd.Series, pd.Series]:
        rows = []
        for dog in range(30):
            age0 = random.normal(8, 2)
            for visit, age in (("base", age0), ("follow", age0 + 3)):
                rows.append(
                    (
                        f"d{dog}{visit}",
                        visit,
                        age,
                        age + random.normal(0, 1.5) - 2 * (visit == "follow"),
                    )
                )
        frame = pd.DataFrame(rows, columns=["id", "group", "age", "clock"]).set_index("id")
        return (
            frame,
            list(frame.index[frame["group"] == "base"]),
            frame["group"] == "follow",
            frame["group"] == "base",
        )

    def imbalanced() -> tuple[pd.DataFrame, list[str], pd.Series, pd.Series]:
        rows = []
        for group, mean_age in (("treated", 12), ("control", 8)):
            for dog in range(40):
                age = random.normal(mean_age, 2)
                rows.append(
                    (
                        f"{group}{dog}",
                        group,
                        age,
                        age + random.normal(0, 1.5) - 2 * (group == "treated"),
                    )
                )
        frame = pd.DataFrame(rows, columns=["id", "group", "age", "clock"]).set_index("id")
        return (
            frame,
            list(frame.index[frame["group"] == "control"]),
            frame["group"] == "treated",
            frame["group"] == "control",
        )

    def randomized() -> tuple[pd.DataFrame, list[str], pd.Series, pd.Series]:
        rows = []
        for arm in ("treated", "control"):
            for dog in range(30):
                age0 = random.normal(8, 2)
                for visit, age in (("base", age0), ("follow", age0 + 3)):
                    effect = -2 * (arm == "treated" and visit == "follow")
                    rows.append(
                        (
                            f"{arm}{dog}{visit}",
                            f"{arm}-{visit}",
                            age,
                            age + random.normal(0, 1.5) + effect,
                        )
                    )
        frame = pd.DataFrame(rows, columns=["id", "group", "age", "clock"]).set_index("id")
        return (
            frame,
            list(frame.index[frame["group"].str.startswith("control")]),
            frame["group"],
            frame["group"],
        )

    designs["randomized difference-in-differences"] = randomized
    designs["single-arm pre-post"] = pre_post
    designs["cross-sectional, treated 4 y older"] = imbalanced
    rows = []
    for name, build in designs.items():
        pooled, reference = [], []
        for _ in range(replicates):
            frame, reference_ids, exposed, comparison = build()
            all_sample = pooled_residual(frame)
            safe = age_acceleration(frame[["clock"]], frame["age"], reference_samples=reference_ids)
            values = safe.to_frame()["clock_acceleration"]
            if exposed.dtype == bool:
                pooled.append(all_sample[exposed].mean() - all_sample[comparison].mean())
                reference.append(values[exposed].mean() - values[comparison].mean())
            else:
                pooled.append(_difference_in_differences(all_sample, frame["group"]))
                reference.append(_difference_in_differences(values, frame["group"]))
        rows.append(
            {
                "design": name,
                "true_effect": -2.0,
                "all_sample_regression": np.mean(pooled),
                "reference_only": np.mean(reference),
            }
        )
    return pd.DataFrame(rows)


def _difference_in_differences(values: pd.Series, groups: pd.Series) -> float:
    means = values.groupby(groups).mean()
    return float(
        (means["treated-follow"] - means["treated-base"])
        - (means["control-follow"] - means["control-base"])
    )


def surrogate_precision(replicates: int) -> pd.DataFrame:
    """Table 6: how many independent units trial-level surrogate validation needs."""
    rows = []
    for correlation in (0.9, 0.7):
        for units in (5, 10, 20, 40):
            table = simulate_trial_level_precision(
                unit_count=units,
                trial_correlation=correlation,
                surrogate_reliability=0.8,
                simulations=replicates,
                bootstrap_samples=200,
                random_seed=units,
            )
            table = table[table["estimable"]]
            rows.append(
                {
                    "units": units,
                    "true_r_squared_trial": correlation**2,
                    "median_interval_width": table["interval_width"].median(),
                    "probability_lower_bound_above_0_5": (table["interval_low"] > 0.5).mean(),
                    "coverage": table["covers_truth"].mean(),
                }
            )
    return pd.DataFrame(rows)


def public_reanalysis(path: Path, permutations: int) -> pd.DataFrame:
    """Table 7: GSE131754 cross-intervention concordance (downloads if absent)."""
    from rejuvenatekit.datasets import (
        INTERVENTION_CONTROLS,
        download_counts,
        filtered_log2_cpm,
        intervention_sample_table,
        read_counts,
    )
    from rejuvenatekit.genomics.concordance import StrataPolicy, concordance_family

    values = filtered_log2_cpm(read_counts(download_counts(path)))
    family = concordance_family(
        values,
        intervention_sample_table(values),
        tuple(
            InterventionContrast(treated_group=treated, control_group=control)
            for treated, control in INTERVENTION_CONTROLS.items()
        ),
        strata_policy=StrataPolicy.OWN,
        permutations=permutations,
    )
    return family.to_frame()


def rmst_interval_coverage(replicates: int) -> pd.DataFrame:
    """Table 8: coverage of RMST difference intervals with few animals per arm."""
    from scipy.stats import norm

    random = np.random.default_rng(808)
    horizon = 800.0
    grid = np.linspace(0, horizon, 100_001)
    truth = np.trapezoid(np.exp(-((grid / 1000) ** 2)), grid) - np.trapezoid(
        np.exp(-((grid / 900) ** 2)), grid
    )
    rows = []
    for per_arm in (10, 15, 20):
        textbook = corrected = valid = 0
        for _ in range(replicates):
            arms = []
            for scale in (1000.0, 900.0):
                lifetimes = random.weibull(2, per_arm) * scale
                censoring = random.uniform(300, 1500, per_arm)
                arms.append((np.minimum(lifetimes, censoring), lifetimes <= censoring))
            try:
                report = compare_survival_to_control({"treated": arms[0]}, arms[1], horizon=horizon)
            except ValueError:
                continue  # an arm's last animal was censored before the horizon
            valid += 1
            low, high = report.contrasts[0].confidence_interval
            corrected += low <= truth <= high
            raw = [
                restricted_mean_survival(*arm, horizon, small_sample_correction=False)
                for arm in arms
            ]
            error = np.hypot(raw[0][1], raw[1][1])
            textbook += abs(raw[0][0] - raw[1][0] - truth) <= norm.ppf(0.975) * error
        rows.append(
            {
                "animals_per_arm": per_arm,
                "studies_analyzable": valid,
                "textbook_normal_interval": textbook / max(valid, 1),
                "corrected_welch_t_interval": corrected / max(valid, 1),
            }
        )
    return pd.DataFrame(rows)


def staged_design_variances() -> pd.DataFrame:
    """Table 9: interaction variance of staged two-cohort designs (exact)."""
    contrast = interaction_contrast("AB", "A", "B", "control")
    first = CohortAllocation(name="cohort1", animals={"control": 20, "A": 20, "B": 20})
    designs = {
        "all four arms in one cohort": [
            CohortAllocation(name="single", animals={"control": 20, "A": 20, "B": 20, "AB": 20})
        ],
        "cohort 2 = AB + control": [
            first,
            CohortAllocation(name="c2", animals={"AB": 20, "control": 20}),
        ],
        "cohort 2 = AB + A": [first, CohortAllocation(name="c2", animals={"AB": 20, "A": 20})],
        "cohort 2 = AB + A + B": [
            first,
            CohortAllocation(name="c2", animals={"AB": 20, "A": 20, "B": 20}),
        ],
    }
    return pd.DataFrame(
        {
            "design": name,
            "animals": sum(sum(item.animals.values()) for item in cohorts),
            "interaction_variance_sigma2_over_20": DesignGraph(cohorts).contrast_variance(contrast)
            * 20,
        }
        for name, cohorts in designs.items()
    )


def _itp_contrasts(
    frame: pd.DataFrame,
    sex: str,
    control: str,
    horizon: float,
    groups: list[str] | None = None,
) -> tuple[SurvivalContrast, ...]:
    subset = frame[frame.sex == sex]
    if groups is not None:
        subset = subset[subset.group.isin(groups)]
    return compare_survival_to_control_stratified(
        subset,
        time_column="age_days",
        event_column="died",
        group_column="group",
        control_label=control,
        strata_column="site",
        horizon=horizon,
    ).contrasts


def itp_reanalysis(cache: Path) -> pd.DataFrame:
    """Table 10: ITP C2011/C2009 site-stratified RMST and cross-cohort additivity."""
    import warnings

    from scipy.stats import t as student_t

    from rejuvenatekit.datasets.itp import download_itp_lifespan, read_itp_lifespan

    warnings.filterwarnings("ignore", module="openpyxl")
    c2011 = read_itp_lifespan(download_itp_lifespan("C2011", cache / "ITP_C2011_Lifespan.xlsx"))
    c2009 = read_itp_lifespan(download_itp_lifespan("C2009", cache / "ITP_C2009_Lifespan.xlsx"))
    rows = []
    for sex in ("f", "m"):
        horizon = float(
            np.floor(
                min(
                    np.percentile(
                        frame.loc[(frame.group == "Control") & (frame.sex == sex), "age_days"], 90
                    )
                    for frame in (c2011, c2009)
                )
                / 50
            )
            * 50
        )

        for item in _itp_contrasts(c2011, sex, "Control", horizon):
            rows.append(
                {
                    "sex": sex,
                    "contrast": f"C2011 {item.label}",
                    "estimate_days": item.estimate,
                    "ci_low": item.confidence_interval[0],
                    "ci_high": item.confidence_interval[1],
                    "holm_p": item.adjusted_p_value,
                    "log_rank_p": item.log_rank_p_value,
                }
            )
        added = _itp_contrasts(c2011, sex, "Met", horizon, ["Met", "MetRapa"])[0]
        alone = _itp_contrasts(c2009, sex, "Control", horizon, ["Control", "Rapa_mid"])[0]
        variance = added.standard_error**2 + alone.standard_error**2
        df = variance**2 / (
            added.standard_error**4 / added.degrees_of_freedom
            + alone.standard_error**4 / alone.degrees_of_freedom
        )
        estimate = added.estimate - alone.estimate
        half = float(student_t.ppf(0.975, df)) * np.sqrt(variance)
        rows.append(
            {
                "sex": sex,
                "contrast": "departure from additivity",
                "estimate_days": estimate,
                "ci_low": estimate - half,
                "ci_high": estimate + half,
                "holm_p": None,
                "log_rank_p": None,
            }
        )
    return pd.DataFrame(rows)


def itp_design_prediction(cache: Path) -> pd.DataFrame:
    """Table 11: design-graph prediction of the ITP interaction standard error."""
    import warnings

    from rejuvenatekit.datasets.itp import download_itp_lifespan, read_itp_lifespan

    warnings.filterwarnings("ignore", module="openpyxl")
    c2011 = read_itp_lifespan(download_itp_lifespan("C2011", cache / "ITP_C2011_Lifespan.xlsx"))
    c2009 = read_itp_lifespan(download_itp_lifespan("C2009", cache / "ITP_C2009_Lifespan.xlsx"))
    contrast = interaction_contrast("MetRapa", "Met", "Rapa", "Control")
    rows = []
    for sex in ("f", "m"):
        first = c2011[(c2011.sex == sex) & c2011.group.isin(["Control", "Met", "MetRapa"])]
        second = c2009[(c2009.sex == sex) & c2009.group.isin(["Control", "Rapa_mid"])]
        frame = pd.concat(
            [
                first.assign(block="C2011-" + first.site),
                second.assign(
                    block="C2009-" + second.site, group=second.group.replace({"Rapa_mid": "Rapa"})
                ),
            ]
        )
        capped = np.minimum(frame.age_days, 1050.0)
        cells = frame.groupby(["block", "group"])
        residual = capped - capped.groupby([frame.block, frame.group]).transform("mean")
        variance = float((residual**2).sum() / (len(frame) - cells.ngroups))
        cohorts = [
            CohortAllocation(name=name, animals=block.group.value_counts().to_dict())
            for name, block in frame.groupby("block")
        ]
        concurrent = []
        for name, block in first.assign(block="C2011-" + first.site).groupby("block"):
            counts = block.group.value_counts().to_dict()
            counts["Rapa"] = counts["Met"]
            concurrent.append(CohortAllocation(name=name, animals=counts))
        rows.append(
            {
                "sex": sex,
                "predicted_interaction_se_days": float(
                    np.sqrt(
                        DesignGraph(cohorts).contrast_variance(contrast, residual_variance=variance)
                    )
                ),
                "mice_actual_design": len(frame),
                "predicted_se_with_rapa_arm_in_c2011": float(
                    np.sqrt(
                        DesignGraph(concurrent).contrast_variance(
                            contrast, residual_variance=variance
                        )
                    )
                ),
                "mice_with_rapa_arm_in_c2011": sum(
                    sum(item.animals.values()) for item in concurrent
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Run every table and write CSVs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="few replicates, for smoke tests")
    parser.add_argument("--output", type=Path, default=Path("paper/results"))
    parser.add_argument("--gse131754", type=Path, default=None, help="count-matrix cache path")
    parser.add_argument("--itp", type=Path, default=None, help="ITP lifespan cache directory")
    args = parser.parse_args()
    scale = 0.02 if args.quick else 1.0
    replicates = lambda full: max(int(full * scale), 3)  # noqa: E731
    tables: dict[str, Callable[[], pd.DataFrame]] = {
        "table1_detector_calibration": lambda: detector_calibration(replicates(2_000)),
        "table2_fusion_coverage": lambda: fusion_coverage(replicates(10_000)),
        "table3_small_sample_intervals": lambda: small_sample_intervals(replicates(4_000)),
        "table4_shared_control_concordance": lambda: shared_control_concordance(replicates(100)),
        "table5_age_acceleration_leakage": lambda: age_acceleration_leakage(replicates(300)),
        "table6_surrogate_precision": lambda: surrogate_precision(replicates(150)),
        "table8_rmst_interval_coverage": lambda: rmst_interval_coverage(replicates(3_000)),
        "table9_staged_design_variances": staged_design_variances,
    }
    if args.gse131754 is not None:
        tables["table7_gse131754_concordance"] = lambda: public_reanalysis(
            args.gse131754, 19 if args.quick else 999
        )
    if args.itp is not None:
        tables["table10_itp_lifespan"] = lambda: itp_reanalysis(args.itp)
        tables["table11_itp_design_prediction"] = lambda: itp_design_prediction(args.itp)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, build in tables.items():
        table = build()
        table.to_csv(args.output / f"{name}.csv", index=False)
        print(f"\n{name}")
        print(table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
