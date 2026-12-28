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
import numpy.typing as npt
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


def reprogramming_artifacts(replicates: int) -> pd.DataFrame:
    """Three ways a reprogramming analysis manufactures an effect from a true null.

    Each row simulates data with **no treatment effect whatsoever** and reports what the naive
    analysis concludes. These are the errors this package was built to catch, and all three were
    committed in its own analyses before being caught, so the point is not that they are exotic.

    The circular axis is the one worth knowing: defining an aging signature from young versus old
    and then scoring the controls that defined it on it pushes those controls outward along the
    axis, because they partly fit their own noise. An independent treatment group cannot, so it
    lands closer to young for no biological reason. On real mouse OSKM liver this produced 81 per
    cent of a real age gap at p = 0.016; here, with a known-zero ground truth, it produces a large
    apparent rejuvenation at a false-positive rate far above nominal.
    """
    generator = np.random.default_rng(17)
    probes, rows = 2_000, []

    circular_hits = circular_effect = held_out_hits = held_out_effect = 0.0
    disjoint_hits = disjoint_effect = disjoint_runs = 0.0
    for _ in range(replicates):
        drift = generator.normal(0.0, 1.0, probes)

        def arm(age: float, pattern: np.ndarray = drift, count: int = 5) -> np.ndarray:
            return np.column_stack(
                [
                    0.5 + pattern * age * 0.01 + generator.normal(0.0, 0.03, probes)
                    for _ in range(count)
                ]
            )

        young, old, treated = arm(0.0), arm(1.0), arm(1.0)  # treated == old: no effect at all
        base = young.mean(axis=1)
        axis = old.mean(axis=1) - base
        scale = float(axis @ axis)
        if scale <= 0:
            continue

        def score(
            block: np.ndarray, ref: np.ndarray, direction: np.ndarray, size: float
        ) -> np.ndarray:
            return np.array(
                [
                    float(((block[:, index] - ref) @ direction) / size)
                    for index in range(block.shape[1])
                ]
            )

        naive_control = score(old, base, axis, scale)
        naive_treated = score(treated, base, axis, scale)
        # Leave-one-out: each control scored on an axis built without it.
        honest_control = []
        for index in range(old.shape[1]):
            rest = np.delete(old, index, axis=1).mean(axis=1) - base
            honest_control.append(float(((old[:, index] - base) @ rest) / float(rest @ rest)))
        honest_control = np.array(honest_control)
        # Disjoint: a separate control group that took no part in building the axis.
        split_axis = old[:, :2].mean(axis=1) - base
        split_scale = float(split_axis @ split_axis)
        disjoint_control = (
            score(old[:, 2:], base, split_axis, split_scale) if split_scale > 0 else None
        )
        disjoint_treated = (
            score(treated, base, split_axis, split_scale) if split_scale > 0 else None
        )
        if disjoint_control is not None and disjoint_treated is not None:
            spread = float(
                np.sqrt(
                    disjoint_treated.var(ddof=1) / len(disjoint_treated)
                    + disjoint_control.var(ddof=1) / len(disjoint_control)
                )
            )
            gap = float(disjoint_treated.mean() - disjoint_control.mean())
            disjoint_effect += gap
            disjoint_hits += spread > 0 and abs(gap / spread) > 2.3
            disjoint_runs += 1
        for label, control in (("circular", naive_control), ("held_out", honest_control)):
            difference = float(naive_treated.mean() - control.mean())
            error = float(
                np.sqrt(
                    naive_treated.var(ddof=1) / len(naive_treated)
                    + control.var(ddof=1) / len(control)
                )
            )
            significant = error > 0 and abs(difference / error) > 2.3
            if label == "circular":
                circular_effect += difference
                circular_hits += significant
            else:
                held_out_effect += difference
                held_out_hits += significant
    rows.append(
        {
            "error": "age axis scored on its own controls",
            "true effect": 0.0,
            "apparent effect": circular_effect / replicates,
            "false positive rate": circular_hits / replicates,
            "after the guard": held_out_effect / replicates,
            "rate after": held_out_hits / replicates,
        }
    )
    rows.append(
        {
            "error": "  the same, leave-one-out only",
            "true effect": 0.0,
            "apparent effect": held_out_effect / replicates,
            "false positive rate": held_out_hits / replicates,
            "after the guard": disjoint_effect / max(disjoint_runs, 1.0),
            "rate after": disjoint_hits / max(disjoint_runs, 1.0),
        }
    )

    # Arrays counted as animals: six tissues per animal, pooled as if independent.
    naive_hits = clustered_hits = 0.0
    for _ in range(replicates):

        def animals(count: int) -> tuple[np.ndarray, np.ndarray]:
            offsets = generator.normal(0.0, 1.0, count)
            arrays = np.concatenate(
                [offsets[index] + generator.normal(0.0, 0.4, 6) for index in range(count)]
            )
            return arrays, offsets

        treated_arrays, treated_animals = animals(5)
        control_arrays, control_animals = animals(5)
        for label, (a, b) in (
            ("arrays", (treated_arrays, control_arrays)),
            ("animals", (treated_animals, control_animals)),
        ):
            error = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
            significant = error > 0 and abs(float(a.mean() - b.mean()) / error) > 2.3
            if label == "arrays":
                naive_hits += significant
            else:
                clustered_hits += significant
    rows.append(
        {
            "error": "arrays counted as animals",
            "true effect": 0.0,
            "apparent effect": float("nan"),
            "false positive rate": naive_hits / replicates,
            "after the guard": float("nan"),
            "rate after": clustered_hits / replicates,
        }
    )

    # Age-imbalanced arms: a clock reads age, so unmatched arms differ whatever the treatment did.
    unmatched_effect = matched_effect = 0.0
    for _ in range(replicates):
        treated_ages = generator.uniform(1.75, 2.25, 13)
        control_ages = generator.uniform(0.25, 2.25, 17)

        def reading(ages: np.ndarray) -> np.ndarray:
            return ages + generator.normal(0.0, 0.2, len(ages))

        unmatched_effect += float(reading(treated_ages).mean() - reading(control_ages).mean())
        kept = control_ages[control_ages >= treated_ages.min()]
        if len(kept) >= 2:
            matched_effect += float(reading(treated_ages).mean() - reading(kept).mean())
    rows.append(
        {
            "error": "age-imbalanced comparator arms",
            "true effect": 0.0,
            "apparent effect": unmatched_effect / replicates,
            "false positive rate": float("nan"),
            "after the guard": matched_effect / replicates,
            "rate after": float("nan"),
        }
    )
    return pd.DataFrame(rows)


def confounder_bound(replicates: int) -> pd.DataFrame:
    """Table 13: how large a hidden direction must be to erase a retained-rejuvenation claim.

    The retained term of a subspace decomposition is a fixed linear functional of the contrast,
    so the smallest unmeasured direction that erases a reading of it has a closed form. What the
    closed form does not say is whether a direction that size would have been noticed, and that is
    the number a reviewer needs. Each row fixes a retained effect in years on a 353-CpG clock with
    three measured identity directions, then reports the confounder that erases it in three units:
    as a share of the movement the subspace leaves unexplained, as a multiple of the array's own
    per-CpG noise, and as the power a reference arm of two or five would have had to see it
    while searching blind, with the significance level divided by the number of CpGs.

    ``verified_retained_years`` is the empirical check: the bounded confounder is subtracted from
    the contrast and the decomposition is rerun. It returns zero, and a confounder at nine tenths
    of the bound (``retained_at_ninety_percent``) does not, which is what makes the figure a floor
    rather than an estimate.
    """
    from rejuvenatekit.confounding import bound_unmeasured_confounding, confounder_detectability
    from rejuvenatekit.reprogramming import (
        LinearClock,
        decompose_contrast_subspace,
        identity_subspace,
    )

    generator = np.random.default_rng(29)
    probes = tuple(f"cg{index:08d}" for index in range(353))
    weights = generator.normal(0.0, 0.05, len(probes))
    clock = LinearClock(
        name="353-CpG linear clock",
        coefficients=tuple(zip(probes, (float(value) for value in weights), strict=True)),
    )
    rows = []
    for retained_years, assay_noise in ((2.0, 0.015), (1.0, 0.015), (0.5, 0.015), (0.25, 0.015)):
        erased, at_ninety, required = [], [], []
        shares, multiples, small_power, large_power = [], [], [], []
        for _ in range(replicates):
            origin = generator.uniform(0.3, 0.7, len(probes))
            directions = {
                "pluripotency": generator.normal(0.0, 0.08, len(probes)),
                "culture duration": generator.normal(0.0, 0.05, len(probes)),
                "vector exposure": generator.normal(0.0, 0.04, len(probes)),
            }
            frame: dict[str, np.ndarray] = {}
            specification: list[dict[str, object]] = []
            for name, vector in directions.items():
                origins = [f"{name}-origin{index}" for index in range(3)]
                targets = [f"{name}-target{index}" for index in range(3)]
                for column in origins:
                    frame[column] = origin + generator.normal(0.0, assay_noise, len(probes))
                for column in targets:
                    frame[column] = (
                        origin + vector + generator.normal(0.0, assay_noise, len(probes))
                    )
                specification.append({"name": name, "origin": origins, "target": targets})
            frame["replicate-a"] = origin + generator.normal(0.0, assay_noise, len(probes))
            frame["replicate-b"] = origin + generator.normal(0.0, assay_noise, len(probes))
            profiles = pd.DataFrame(frame, index=list(probes))
            subspace = identity_subspace(
                profiles,
                directions=specification,
                cpgs=clock.cpgs,
                replicate_pairs=[("replicate-a", "replicate-b")],
            )
            basis = np.column_stack(list(directions.values()))

            def off_subspace(vector: np.ndarray, columns: np.ndarray = basis) -> np.ndarray:
                return vector - columns @ np.linalg.lstsq(columns, vector, rcond=None)[0]

            # A retained part the subspace cannot explain, carrying exactly
            # ``retained_years`` on the clock. Its clock-visible component is set along
            # the clock's own off-subspace direction, whose reading is stable, rather
            # than by rescaling a random vector whose reading can be near zero.
            readable = off_subspace(weights)
            unit = readable / float(np.linalg.norm(readable))
            extra = off_subspace(generator.normal(0.0, 0.03, len(probes)))
            extra -= unit * float(unit @ extra)
            extra += unit * (retained_years / float(np.linalg.norm(readable)))
            moved = (
                origin
                + 0.2 * directions["pluripotency"]
                + 0.3 * directions["culture duration"]
                + 0.1 * directions["vector exposure"]
                + extra
            )
            control = pd.Series(origin, index=list(probes))
            treated = pd.Series(moved, index=list(probes))
            bound = bound_unmeasured_confounding(
                clock, subspace, control=control, treated=treated, label="retained claim"
            )
            step = bound.as_series() * bound.required_norm_unmeasured
            for factor, sink in ((1.0, erased), (0.9, at_ninety)):
                split = decompose_contrast_subspace(
                    clock,
                    subspace,
                    control=control,
                    treated=treated - step * factor,
                    label="retained claim",
                    unit="contrast",
                )
                sink.append(split.retained_years)
            required.append(bound.required_norm_unmeasured)
            shares.append(bound.share_of_unexplained)
            multiples.append(bound.noise_multiple)
            blind = 0.05 / len(probes)
            small_power.append(
                confounder_detectability(
                    bound, control_samples=2, treated_samples=2, alpha=blind
                ).power
            )
            large_power.append(
                confounder_detectability(
                    bound, control_samples=5, treated_samples=5, alpha=blind
                ).power
            )
        rows.append(
            {
                "retained_years": retained_years,
                "assay_noise_per_cpg": assay_noise,
                "required_norm": float(np.mean(required)),
                "share_of_unexplained": float(np.mean(shares)),
                "noise_multiple": float(np.mean(multiples)),
                "blind_power_2_per_arm": float(np.mean(small_power)),
                "blind_power_5_per_arm": float(np.mean(large_power)),
                "verified_retained_years": float(np.mean(erased)),
                "retained_at_ninety_percent": float(np.mean(at_ninety)),
            }
        )
    return pd.DataFrame(rows)


def clustered_interaction_calibration(replicates: int) -> pd.DataFrame:
    """Table 14: type I error of the 2x2 interaction test when cages are the unit assigned.

    Animals in a cage share food, microbiota, handling and rack position. The lifespan
    comparisons and the longitudinal treatment-effect evaluator already resample whole
    cages; the factorial analyses did not, and this is what that cost. Each row simulates a
    true null -- no interaction at all -- with a cage random effect of the stated
    intraclass correlation, fits the declared animal-level factorial model, and reports how
    often the interaction is called significant at a nominal 5%.

    HC3 is the package's default and does nothing here, because the problem is correlation
    between animals rather than unequal variance across them. CR2 with Bell-McCaffrey
    degrees of freedom is the fix, and the last column is the price: the same simulation
    with a one-standard-deviation interaction, showing the power those cages actually buy.
    """
    from scipy.stats import t as student_t

    from rejuvenatekit.combinations import CovarianceEstimator, _fit_regression

    generator = np.random.default_rng(37)
    rows = []
    for cages_per_cell, animals_per_cage, icc in (
        (5, 4, 0.2),
        (8, 4, 0.2),
        (12, 4, 0.2),
        (8, 8, 0.3),
        (20, 4, 0.1),
    ):
        design_rows, labels = [], []
        for first, second in ((0, 0), (1, 0), (0, 1), (1, 1)):
            for cage in range(cages_per_cell):
                for _ in range(animals_per_cage):
                    design_rows.append([1.0, float(first), float(second), float(first * second)])
                    labels.append(f"cage-{first}{second}-{cage}")
        design = np.asarray(design_rows, dtype=np.float64)
        residual_df = len(design) - design.shape[1]
        cages = sorted(set(labels))
        membership = np.asarray([cages.index(label) for label in labels])
        # A one-standard-deviation interaction, which is a large preclinical effect.
        effect = 1.0
        counts = {"classical": 0, "hc3": 0, "cluster_robust": 0, "powered": 0}
        for _ in range(replicates):
            shared = generator.normal(0.0, np.sqrt(icc), len(cages))
            noise = generator.normal(0.0, np.sqrt(1 - icc), len(design))
            null_response = shared[membership] + noise
            powered_response = null_response + effect * design[:, 3]
            for name, estimator in (
                ("classical", CovarianceEstimator.CLASSICAL),
                ("hc3", CovarianceEstimator.HC3),
                ("cluster_robust", CovarianceEstimator.CLUSTER_ROBUST),
            ):
                clustered = estimator is CovarianceEstimator.CLUSTER_ROBUST
                beta, covariance, degrees = _fit_regression(
                    design,
                    null_response,
                    estimator,
                    residual_df,
                    labels if clustered else None,
                )
                statistic = beta[3] / np.sqrt(covariance[3, 3])
                critical = float(student_t.ppf(0.975, degrees[3]))
                counts[name] += int(abs(statistic) > critical)
            beta, covariance, degrees = _fit_regression(
                design,
                powered_response,
                CovarianceEstimator.CLUSTER_ROBUST,
                residual_df,
                labels,
            )
            statistic = beta[3] / np.sqrt(covariance[3, 3])
            counts["powered"] += int(abs(statistic) > float(student_t.ppf(0.975, degrees[3])))
        rows.append(
            {
                "cages_per_cell": cages_per_cell,
                "animals_per_cage": animals_per_cage,
                "intraclass_correlation": icc,
                "design_effect": 1 + (animals_per_cage - 1) * icc,
                "classical_false_positive": counts["classical"] / replicates,
                "hc3_false_positive": counts["hc3"] / replicates,
                "cluster_robust_false_positive": counts["cluster_robust"] / replicates,
                "cluster_robust_power_at_one_sigma": counts["powered"] / replicates,
            }
        )
    return pd.DataFrame(rows)


def clustered_dunnett_calibration(replicates: int) -> pd.DataFrame:
    """Table 15: familywise error of many-to-one comparisons when cages are assigned.

    Dunnett's procedure is already the answer to several arms sharing one control, and the
    package has used it since the first release. It assumes independent observations, which
    a cage-housed study does not supply. Each row simulates a true null with four arms and
    one shared control, every group housed in cages of the stated size, and reports how
    often at least one arm is called significant at a nominal 5%.

    The fix is to compare cluster means, which with equal cage sizes is exact rather than
    approximate: cage means are independent within an arm, and the test then carries
    cage-level degrees of freedom. The cost is the same as everywhere else in clustered
    design -- the effective sample size is the cage count, not the animal count.
    """
    from rejuvenatekit.many_to_one import compare_arms_to_control

    generator = np.random.default_rng(43)
    rows = []
    for cages_per_group, animals_per_cage, icc in ((4, 4, 0.2), (6, 4, 0.2), (8, 2, 0.3)):
        names = tuple(f"arm{index}" for index in range(4))
        labels = {
            name: [
                f"{name}-cage{cage}"
                for cage in range(cages_per_group)
                for _ in range(animals_per_cage)
            ]
            for name in names
        }
        control_labels = [
            f"control-cage{cage}"
            for cage in range(cages_per_group)
            for _ in range(animals_per_cage)
        ]

        def draw(
            cages: int = cages_per_group,
            animals: int = animals_per_cage,
            correlation: float = icc,
        ) -> npt.NDArray[np.float64]:
            shared = generator.normal(0.0, np.sqrt(correlation), cages)
            within = generator.normal(0.0, np.sqrt(1 - correlation), cages * animals)
            return np.repeat(shared, animals) + within

        counts = {"animal": 0, "cage": 0}
        for _ in range(replicates):
            arms = {name: draw() for name in names}
            control = draw()
            naive = compare_arms_to_control(arms, control)
            clustered = compare_arms_to_control(
                arms, control, clusters=labels, control_clusters=control_labels
            )
            counts["animal"] += int(any(item.adjusted_p_value < 0.05 for item in naive.comparisons))
            counts["cage"] += int(
                any(item.adjusted_p_value < 0.05 for item in clustered.comparisons)
            )
        rows.append(
            {
                "arms": len(names),
                "cages_per_group": cages_per_group,
                "animals_per_cage": animals_per_cage,
                "intraclass_correlation": icc,
                "animal_level_familywise_error": counts["animal"] / replicates,
                "cage_mean_familywise_error": counts["cage"] / replicates,
            }
        )
    return pd.DataFrame(rows)


def hazard_model_calibration(replicates: int) -> pd.DataFrame:
    """Table 16: what a hazard ratio is worth in a cage-housed study, and when it lies.

    Three things are measured on the same simulated designs. First, how often a 95%
    interval for the hazard ratio covers the truth when cage-mates share a frailty and the
    model-based standard error is used, which is what fitting animals as independent gives.
    Second, the same with the Lin-Wei sandwich over cages. Third, how often the
    Schoenfeld-residual test rejects proportional hazards -- in the first rows, where the
    hazards really are proportional, that is its false-positive rate, and in the last row,
    where the treatment's effect fades after an early protected period, it is its power.

    The frailty rows are the reason the module exists in the form it does: a hazard ratio
    is reported with an interval, and an interval that covers 80% of the time is a
    different claim from the one its label makes.
    """
    from rejuvenatekit.hazard import fit_cox_model

    generator = np.random.default_rng(53)
    rows = []
    scenarios = (
        ("independent animals", 0.0, 1.8, False, 6),
        ("cage frailty sd 0.5", 0.5, 1.8, False, 6),
        ("cage frailty sd 0.7", 0.7, 1.8, False, 6),
        ("fading effect, 60 animals", 0.0, 1.8, True, 6),
        ("fading effect, 200 animals", 0.0, 1.8, True, 20),
    )
    animals_per_cage = 5
    for label, frailty_sd, hazard_ratio, fading, cages_per_arm in scenarios:
        covered_model = covered_robust = flagged = 0
        truth = 0.0 if fading else float(np.log(hazard_ratio))
        for _ in range(replicates):
            times, labels, treated = [], [], []
            for arm in (0.0, 1.0):
                for cage in range(cages_per_arm):
                    shared = float(np.exp(generator.normal(0.0, frailty_sd))) if frailty_sd else 1.0
                    rate = shared * (hazard_ratio if arm == 1.0 else 1.0)
                    for _ in range(animals_per_cage):
                        if fading and arm == 1.0:
                            early = float(generator.exponential(scale=1 / shared / 1.0)) * 2
                            draw = (
                                early
                                if early < 0.8
                                else 0.8 + float(generator.exponential(scale=1 / shared))
                            )
                        else:
                            draw = float(generator.exponential(scale=1 / rate))
                        times.append(draw)
                        labels.append(f"cage-{int(arm)}-{cage}")
                        treated.append(arm)
            frame = pd.DataFrame({"treated": treated})
            events = np.ones(len(times), dtype=bool)
            plain = fit_cox_model(times, events, frame)
            clustered = fit_cox_model(times, events, frame, cluster=labels)
            low, high = plain.coefficients[0].confidence_interval
            covered_model += int(low <= truth <= high)
            low, high = clustered.coefficients[0].confidence_interval
            covered_robust += int(low <= truth <= high)
            flagged += int(plain.proportional_hazards[0].p_value < 0.05)
        rows.append(
            {
                "scenario": label,
                "cages_per_arm": cages_per_arm,
                "animals_per_cage": animals_per_cage,
                # A fading effect has no single true hazard ratio, so coverage of one is
                # not a quantity: those rows measure the assumption test alone.
                "model_based_coverage": float("nan") if fading else covered_model / replicates,
                "cluster_robust_coverage": float("nan") if fading else covered_robust / replicates,
                "proportional_hazards_rejected": flagged / replicates,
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
        "table12_reprogramming_artifacts": lambda: reprogramming_artifacts(replicates(400)),
        "table13_confounder_bound": lambda: confounder_bound(replicates(200)),
        "table14_clustered_interaction": lambda: clustered_interaction_calibration(
            replicates(2_000)
        ),
        "table15_clustered_dunnett": lambda: clustered_dunnett_calibration(replicates(600)),
        "table16_hazard_model": lambda: hazard_model_calibration(replicates(1_000)),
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
