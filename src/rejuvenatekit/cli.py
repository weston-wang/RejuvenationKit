"""Command-line entry points for analyses that need no Python.

``rejuvenatekit reprogramming`` takes a methylation matrix, a sample sheet and one or
more clock coefficient files, and reports how much of each clock change is attributable
to movement along the dedifferentiation axis and how much survives it, with donor-level
intervals, the induction window, the assay-noise budget and the power a target effect
needs. It exists so a programme can answer "how much of this is rejuvenation?" on its own
data without writing Python.

``rejuvenatekit lifespan`` turns a CSV of individual lifespans into a Markdown
report: restricted mean survival time for every arm against control, by sex if
requested, stratified by site and clustered by cage if those columns exist.
The report states the methods, the horizon rule, the software version and the
input file's SHA-256, so a reader can reproduce it exactly.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from rejuvenatekit import __version__
from rejuvenatekit.calibration import MINIMUM_TRUSTWORTHY_SLOPE
from rejuvenatekit.clock_fitting import clock_resolution, fit_clock
from rejuvenatekit.reprogramming import (
    LinearClock,
    clock_exposure,
    contrasts_from_frame,
    contrasts_from_frame_subspace,
    dedifferentiation_axis,
    donors_needed_for_retained_rejuvenation,
    identity_subspace,
    recommend_induction_window,
    retained_noise_budget,
    summarize_retained_rejuvenation,
)
from rejuvenatekit.survival import (
    RestrictedMeanSurvivalReport,
    compare_survival_to_control_stratified,
)


def _truthy(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.strip().str.lower()
    mapping = {
        "1": True,
        "true": True,
        "dead": True,
        "died": True,
        "yes": True,
        "0": False,
        "false": False,
        "censored": False,
        "removed": False,
        "no": False,
        "alive": False,
    }
    unknown = sorted(set(text).difference(mapping))
    if unknown:
        raise ValueError(
            f"unrecognized event values {unknown[:5]}; use 1/0, true/false or dead/censored"
        )
    return text.map(mapping).astype(bool)


def _horizon(frame: pd.DataFrame, args: argparse.Namespace) -> float:
    if args.horizon is not None:
        return float(args.horizon)
    controls = frame.loc[frame[args.group] == args.control, args.time]
    return float(math.floor(np.percentile(controls, 90) / 10) * 10)


def _analyze(
    frame: pd.DataFrame, args: argparse.Namespace, horizon: float
) -> RestrictedMeanSurvivalReport:
    return compare_survival_to_control_stratified(
        frame,
        time_column=args.time,
        event_column="_event",
        group_column=args.group,
        control_label=args.control,
        strata_column=args.strata,
        cluster_column=args.cluster,
        horizon=horizon,
        random_seed=args.seed,
    )


def _table(report: RestrictedMeanSurvivalReport) -> list[str]:
    lines = [
        "| Comparison | RMST gain (days) | 95% CI | Holm p | Log-rank p |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in report.contrasts:
        low, high = item.confidence_interval
        lines.append(
            f"| {item.label} | {item.estimate:+.1f} | {low:+.1f} to {high:+.1f} | "
            f"{item.adjusted_p_value:.3g} | {item.log_rank_p_value:.3g} |"
        )
    lines += [
        "",
        "| Group | Animals | Deaths | Mean RMST across strata (days) |",
        "|---|---:|---:|---:|",
    ]
    for arm in report.arms:
        lines.append(f"| {arm.arm} | {arm.subjects} | {arm.deaths} | {arm.restricted_mean:.1f} |")
    return lines


def lifespan_report(args: argparse.Namespace) -> str:
    """Build the Markdown lifespan report."""
    data = args.csv.read_bytes()
    frame = pd.read_csv(args.csv)
    needed = [
        args.time,
        args.event,
        args.group,
        *(c for c in (args.strata, args.cluster, args.by) if c),
    ]
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing columns {missing}; available: {list(frame.columns)}")
    frame = frame.dropna(subset=needed).copy()
    frame[args.group] = frame[args.group].astype(str)
    frame["_event"] = _truthy(frame[args.event])
    frame[args.time] = pd.to_numeric(frame[args.time], errors="raise").astype(float)
    if args.control not in set(frame[args.group]):
        raise ValueError(f"control group {args.control!r} not found in column {args.group!r}")

    horizon_rule = (
        f"fixed by the user at {args.horizon:g}"
        if args.horizon is not None
        else "the 90th percentile of control lifespans (rounded down to 10), computed before "
        "treated arms are analyzed"
    )
    strata_text = (
        f"differences computed within each {args.strata!r} value and combined"
        if args.strata
        else "none"
    )
    cluster_text = (
        f"whole {args.cluster!r} units resampled for uncertainty (cage bootstrap)"
        if args.cluster
        else "animals treated as independent"
    )
    lines = [
        f"# Lifespan report: {args.csv.name}",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M UTC} by RejuvenateKit {__version__}.",
        f"Input SHA-256: `{sha256(data).hexdigest()}` ({len(frame)} animals analyzed).",
        "",
        "## Methods",
        "",
        "Each arm is compared with the control group by restricted mean survival time (RMST): the "
        "area under the Kaplan-Meier curve up to a horizon, equal to mean lifespan counted up to "
        "that age. It needs no proportional-hazards assumption.",
        "",
        f"- Horizon: {horizon_rule}.",
        f"- Strata: {strata_text}.",
        f"- Clusters: {cluster_text}.",
        "- Intervals: small-sample-corrected variance with Welch-Satterthwaite t.",
        "- Multiplicity: Holm adjustment across arms compared with the same control.",
        "- Log-rank: stratified when strata are given.",
        "",
        "## Results",
        "",
    ]
    groups = [(None, frame)] if args.by is None else list(frame.groupby(args.by))
    for value, subset in groups:
        horizon = _horizon(subset, args)
        title = "All animals" if value is None else f"{args.by} = {value}"
        lines += [f"### {title} (horizon {horizon:g})", ""]
        lines += _table(_analyze(subset, args, horizon))
        lines.append("")
    lines += [
        "## Interpretation limits",
        "",
        "- RMST describes lifespan up to the horizon only, not survival beyond it.",
        "- A combination arm's gain should be judged against its single agents, not only control.",
        "- Results are only as good as the randomization and the absence of confounding by site, "
        "cohort or handling.",
    ]
    return "\n".join(lines) + "\n"


_SAMPLE_ROLES = (
    "axis_origin",
    "axis_target",
    "control",
    "treated",
    "replicate",
    "reference",
)


def _load_clock_file(specification: str) -> LinearClock:
    """Read ``name=path[:intercept[:transform]]`` into a clock."""
    name, _, rest = specification.partition("=")
    if not name or not rest:
        raise ValueError(f"expected name=path[:intercept[:transform]], got {specification!r}")
    parts = rest.split(":")
    path = Path(parts[0])
    if not path.exists():
        raise ValueError(f"clock file {path} does not exist")
    intercept = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
    transform = parts[2] if len(parts) > 2 and parts[2] else "identity"
    if transform not in ("identity", "horvath_anti_log"):
        raise ValueError(f"unknown transform {transform!r}")
    table = pd.read_csv(path, index_col=0).iloc[:, 0]
    weights = {
        str(cpg): float(value)
        for cpg, value in table.items()
        if str(cpg).startswith(("cg", "ch.", "rs"))
    }
    if not weights:
        raise ValueError(f"{path} holds no probe coefficients in its first column")
    return LinearClock(
        name=name,
        coefficients=tuple(weights.items()),
        intercept=intercept,
        transform=transform,  # type: ignore[arg-type]
    )


def _read_sample_sheet(path: Path) -> pd.DataFrame:
    """Validate the sample sheet and return it with normalised columns."""
    sheet = pd.read_csv(path)
    if "sample" not in sheet.columns or "role" not in sheet.columns:
        raise ValueError("the sample sheet needs at least 'sample' and 'role' columns")
    sheet["sample"] = sheet["sample"].astype(str)
    # One sample often has several roles at once: a negative control is both the control
    # of its contrast and one half of a technical replicate pair. Roles are therefore
    # semicolon-separated rather than one per row.
    sheet["role"] = sheet["role"].astype(str).str.split(";")
    sheet = sheet.explode("role", ignore_index=True)
    sheet["role"] = sheet["role"].str.strip()
    unknown = sorted(set(sheet["role"]) - set(_SAMPLE_ROLES))
    if unknown:
        raise ValueError(f"unknown roles {unknown}; choose from {list(_SAMPLE_ROLES)}")
    duplicated = sheet.duplicated(subset=["sample", "role"])
    if duplicated.any():
        repeated = sorted(sheet.loc[duplicated, "sample"])
        raise ValueError(f"the sample sheet repeats samples {repeated} in the same role")
    for column in ("unit", "pair", "replicate_group", "duration", "age", "individual"):
        if column not in sheet.columns:
            sheet[column] = None
    return sheet


def _contrast_rows(sheet: pd.DataFrame) -> list[dict[str, object]]:
    """Match treated samples to controls by unit and pair."""
    controls = sheet[sheet["role"] == "control"]
    treated = sheet[sheet["role"] == "treated"]
    if treated.empty or controls.empty:
        raise ValueError("the sample sheet needs at least one 'control' and one 'treated' row")
    keyed = {
        (str(row.unit), str(row.pair)): str(row.sample) for row in controls.itertuples(index=False)
    }
    rows: list[dict[str, object]] = []
    for row in treated.itertuples(index=False):
        control = keyed.get((str(row.unit), str(row.pair)))
        if control is None:
            raise ValueError(
                f"treated sample {row.sample!r} has no control with unit {row.unit!r} "
                f"and pair {row.pair!r}"
            )
        entry: dict[str, object] = {
            "treated": str(row.sample),
            "control": control,
            "unit": str(row.unit),
            "label": str(row.sample),
        }
        if row.duration is not None and not pd.isna(row.duration):
            entry["duration"] = float(str(row.duration))
        rows.append(entry)
    return rows


def _replicate_pairs(sheet: pd.DataFrame) -> tuple[list[tuple[str, str]], int]:
    """Pair replicate rows that share a replicate_group, and count unpaired groups.

    A group with a single sample carries no information about assay noise, so it is
    skipped rather than refused: a real sample sheet routinely has one array for some
    conditions and two for others. The count is reported so the omission is visible.
    """
    replicates = sheet[sheet["role"] == "replicate"]
    pairs: list[tuple[str, str]] = []
    unpaired = 0
    for _, members in replicates.groupby(replicates["replicate_group"].astype(str)):
        names = sorted(str(item) for item in members["sample"])
        if len(names) % 2:
            unpaired += 1
        for first, second in zip(names[::2], names[1::2], strict=False):
            pairs.append((first, second))
    if not replicates.empty and not pairs:
        raise ValueError(
            "every replicate group holds a single sample; give at least one pair or drop "
            "the replicate rows"
        )
    return pairs, unpaired


def _fit_reference_clock(
    profiles: pd.DataFrame, sheet: pd.DataFrame, args: argparse.Namespace
) -> tuple[LinearClock, list[str]]:
    """Fit a clock on the sheet's ``reference`` rows and report what it can carry.

    The report says plainly whether the clock resolves the age window the study sits in,
    and by how much it attenuates a real change. Both are properties of the reference
    cohort, not of the treatment, and both are invisible in a correlation with age.
    """
    rows = sheet[sheet["role"] == "reference"]
    if rows.empty:
        raise ValueError("--fit-clock needs rows with role 'reference' in the sample sheet")
    if rows["age"].isna().any():
        raise ValueError("every 'reference' row needs an 'age' value to fit a clock")
    ages = {str(row.sample): float(str(row.age)) for row in rows.itertuples(index=False)}
    individuals = {
        str(row.sample): (
            str(row.individual)
            if row.individual is not None and not pd.isna(row.individual)
            else str(row.sample)
        )
        for row in rows.itertuples(index=False)
    }
    fitted = fit_clock(
        profiles,
        ages=ages,
        name=args.fit_clock_name,
        groups=individuals,
        folds=args.fit_clock_folds,
    )
    low = min(ages.values()) if args.window is None else args.window[0]
    high = max(ages.values()) if args.window is None else args.window[1]
    resolution = clock_resolution(fitted, window=(low, high))
    verdict = (
        "it orders the reference individuals in this window by age"
        if resolution.resolves_the_window
        else "**it cannot order the reference individuals in this window by age**, so a "
        "per-individual readout from it is not measurement"
    )
    lines = [
        f"## Fitted clock: {fitted.clock.name}",
        "",
        f"Fitted on {fitted.training_samples} reference array(s) from "
        f"{fitted.training_groups} individual(s), folds over individuals, penalty chosen "
        f"inside each training fold, no treated sample seen.",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Held-out MAE over the training range | {fitted.cross_validated_error:.3f} |",
        f"| The same for a mean-only predictor | {fitted.naive_error:.3f} |",
        f"| Correlation with chronological age | {fitted.cross_validated_correlation:+.3f} |",
        f"| Window examined | {low:g} to {high:g} |",
        f"| Held-out MAE inside the window | {resolution.held_out_error:.3f} |",
        f"| Age-acceleration SD inside the window | {resolution.acceleration_sd:.3f} |",
        f"| Chronological spread inside the window | {resolution.chronological_spread:.3f} |",
        f"| Held-out slope on true age | {resolution.slope:+.3f} "
        f"(SE {resolution.slope_standard_error:.3f}) |",
        "",
        f"The age-acceleration spread is compared with the chronological spread: {verdict}.",
        "",
        "Smallest detectable mean shift: "
        + ", ".join(
            f"{count} unit(s) {resolution.detectable_effect(count):.2f}" for count in (3, 5, 10, 30)
        )
        + ".",
        "",
    ]
    if resolution.slope <= 0:
        lines += [
            "The clock's held-out slope on true age in this window is not positive: inside "
            "this band it runs backwards or not at all. No attenuation correction is "
            "meaningful, and the retained estimates below should not be read as years.",
            "",
        ]
    elif resolution.slope < MINIMUM_TRUSTWORTHY_SLOPE:
        lines += [
            f"A real change registers as {resolution.slope:.2f} of itself, so every estimate "
            f"below is attenuated towards zero by roughly that factor. The correction is not "
            f"applied: below a slope of {MINIMUM_TRUSTWORTHY_SLOPE:.2f} dividing by it "
            f"over-corrects. Refit on reference individuals spread more widely across the "
            f"window.",
            "",
        ]
    else:
        lines += [
            f"A real change registers as {resolution.slope:.2f} of itself. Retained estimates "
            f"below are on the clock's scale; divide by that slope, or call "
            f"`correct_for_attenuation`, to put them on the scale of years.",
            "",
        ]
    return fitted.clock, lines


def reprogramming_report(args: argparse.Namespace) -> str:
    """Build the Markdown rejuvenation-versus-dedifferentiation report."""
    data = args.methylation.read_bytes()
    profiles = pd.read_csv(args.methylation, index_col=0)
    profiles = profiles.loc[
        :, [c for c in profiles.columns if not str(c).startswith("Detection")]
    ].astype(float)
    sheet = _read_sample_sheet(args.samples)
    missing = [name for name in sheet["sample"] if name not in profiles.columns]
    if missing:
        raise ValueError(f"the matrix has no columns for samples {missing[:5]}")
    origin = [str(s) for s in sheet.loc[sheet["role"] == "axis_origin", "sample"]]
    target = [str(s) for s in sheet.loc[sheet["role"] == "axis_target", "sample"]]
    if not origin or not target:
        raise ValueError("the sample sheet needs 'axis_origin' and 'axis_target' rows")
    rows = _contrast_rows(sheet)
    replicates, unpaired = _replicate_pairs(sheet)
    clocks = [_load_clock_file(item) for item in args.clock or ()]
    fitted_lines: list[str] = []
    if args.fit_clock:
        reference_clock, fitted_lines = _fit_reference_clock(profiles, sheet, args)
        clocks.append(reference_clock)
    if not clocks:
        raise ValueError("give at least one --clock, or --fit-clock with reference rows")

    lines = [
        f"# Rejuvenation versus dedifferentiation: {args.title}",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M UTC} by RejuvenateKit {__version__}.",
        f"Matrix SHA-256: `{sha256(data).hexdigest()}` "
        f"({profiles.shape[0]} probes, {profiles.shape[1]} samples).",
        f"Axis: {len(origin)} origin and {len(target)} target reference samples. "
        f"Contrasts: {len(rows)}. Replicate pairs: {len(replicates)}"
        + (f" ({unpaired} replicate group(s) had an odd sample out)." if unpaired else "."),
        "",
        "## Method",
        "",
        "A linear clock is a weight vector, so a clock change splits exactly into the part",
        "attributable to movement along the measured dedifferentiation axis and the part",
        "orthogonal to it. Axis progress `s` is the fraction of the way to the reference",
        "target state, corrected for the sampling noise of the axis itself where replicate",
        "samples are given. Contrasts are averaged within unit before inference.",
        "",
    ]
    lines += fitted_lines
    for clock in clocks:
        shared = [cpg for cpg in clock.cpgs if cpg in profiles.index]
        if len(shared) < 2:
            lines += [f"## {clock.name}", "", "Fewer than two of its CpGs are in the matrix.", ""]
            continue
        retained = frozenset(shared)
        fitted = clock.model_copy(
            update={
                "coefficients": tuple(
                    (cpg, weight) for cpg, weight in clock.coefficients if cpg in retained
                )
            }
        )
        axis = dedifferentiation_axis(
            profiles,
            origin_columns=origin,
            target_columns=target,
            cpgs=fitted.cpgs,
            replicate_pairs=replicates,
        )
        exposure = clock_exposure(fitted, axis, reference_profile=profiles[origin].mean(axis=1))
        complete = (
            f"{exposure.full_transition_years:+.1f} years"
            if exposure.full_transition_years is not None
            else f"{exposure.full_transition_linear_change:+.3f} on the linear scale"
        )
        contrasts = contrasts_from_frame(fitted, axis, profiles, rows)
        report = summarize_retained_rejuvenation(contrasts, clock=fitted.name, axis=axis.name)
        lines += [
            f"## {fitted.name}",
            "",
            f"- CpGs used: {len(fitted.cpgs)} of {len(clock.cpgs)} present in the matrix.",
            f"- Clock exposure to the axis: cos(w, u) = {exposure.cosine:+.3f}; complete "
            f"reprogramming would read {complete}.",
            f"- Axis length corrected for assay noise: {axis.raw_squared_norm:.3f} -> "
            f"{axis.squared_norm:.3f}.",
            "",
            "| Quantity | Estimate | 95% CI |",
            "|---|---:|---|",
            f"| Total clock change | {report.total_years_mean:+.1f} y | |",
            f"| Axis progress | {report.axis_progress_mean:+.3f} | "
            f"{report.axis_progress_interval[0]:+.3f} to {report.axis_progress_interval[1]:+.3f} |",
            f"| Attributable to the axis | {report.dedifferentiation_years_mean:+.1f} y | |",
            f"| **Retained** | **{report.retained_years_mean:+.1f} y** | "
            f"{report.retained_years_interval[0]:+.1f} to "
            f"{report.retained_years_interval[1]:+.1f} |",
            "",
            f"Share of the clock change attributable to the axis: "
            f"{report.share_attributable_to_axis:.0%}. "
            f"p = {report.retained_years_p_value:.3f} on {report.degrees_of_freedom} "
            f"degrees of freedom across {len(report.units)} units.",
            "",
        ]
        durations = [item for item in contrasts if item.duration is not None]
        if durations:
            window = recommend_induction_window(
                contrasts, maximum_axis_progress=args.max_axis_progress
            )
            progress = ", ".join(
                f"{duration:g}: {value:.3f}"
                for duration, value in zip(
                    window.durations, window.axis_progress_by_duration, strict=True
                )
            )
            lines += [
                f"Axis progress by duration -- {progress}. At a "
                f"{args.max_axis_progress:.0%} ceiling the recommended duration is "
                f"{window.recommended_duration} and the first exceeding it is "
                f"{window.first_exceeding_duration}.",
                "",
            ]
        if replicates and len(report.units) >= 2:
            subspace = identity_subspace(
                profiles,
                directions=[{"name": "dedifferentiation", "origin": origin, "target": target}],
                cpgs=fitted.cpgs,
                replicate_pairs=replicates,
            )
            budget = retained_noise_budget(
                fitted,
                subspace,
                contrasts_from_frame_subspace(fitted, subspace, profiles, rows),
                replicates_per_profile=args.arrays_per_profile,
                target_retained_years=args.target_retained_years,
            )
            lines += [
                f"Noise budget at {args.arrays_per_profile} array(s) per profile: observed "
                f"between-unit SD {budget.observed_standard_deviation:.1f} y, of which "
                f"{budget.technical_standard_deviation:.1f} y is assay noise and "
                f"{budget.biological_standard_deviation:.1f} y biological "
                f"({budget.technical_share_of_variance:.0%} of the variance is technical).",
                "",
            ]
            if budget.donors_for_target is not None:
                lines += [
                    f"Units needed for 80% power at "
                    f"{args.target_retained_years:+.0f} y: {budget.donors_for_target}. "
                    f"Arrays per profile that would do it with the units in hand: "
                    f"{budget.replicate_arrays_for_target or 'no number would suffice'}.",
                    "",
                ]
        else:
            spread = (
                float(np.std([item.retained_years for item in contrasts], ddof=1))
                if len(contrasts) > 1
                else 0.0
            )
            if spread > 0:
                needed = donors_needed_for_retained_rejuvenation(
                    retained_years=args.target_retained_years, donor_standard_deviation=spread
                )
                lines += [
                    f"Per-contrast retained scatter {spread:.1f} y; units needed for 80% power "
                    f"at {args.target_retained_years:+.0f} y: {needed}.",
                    "",
                ]
    lines += [
        "## Interpretation limits",
        "",
        "- Low axis progress means the clock drop is not explained by movement toward the",
        "  reference target state in methylation. It is not evidence about transgene",
        "  expression, karyotype or tumourigenicity.",
        "- Only directions with reference samples are projected out. A confounder nobody",
        "  measured reaches the retained component only to the extent that it is",
        "  orthogonal to the directions that were measured. One correlated with them is",
        "  partly absorbed, which biases the identity component too. Checked against a",
        "  real culture-duration direction: 45 per cent of it reached retained.",
        "- Without replicate samples the axis length is uncorrected, which attenuates axis",
        "  progress toward zero and overstates the retained component.",
    ]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(prog="rejuvenatekit", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    lifespan = commands.add_parser("lifespan", help="RMST lifespan report from a CSV")
    lifespan.add_argument("csv", type=Path, help="one row per animal")
    lifespan.add_argument("--time", default="age_days", help="lifespan or censoring age column")
    lifespan.add_argument("--event", default="died", help="1/true/dead for death, 0/false/censored")
    lifespan.add_argument("--group", default="group", help="treatment arm column")
    lifespan.add_argument("--control", default="Control", help="control arm label")
    lifespan.add_argument("--strata", default=None, help="site or batch column, optional")
    lifespan.add_argument("--cluster", default=None, help="cage or litter column, optional")
    lifespan.add_argument("--by", default=None, help="analyze separately by this column, e.g. sex")
    lifespan.add_argument(
        "--horizon", type=float, default=None, help="RMST horizon; default 90th control percentile"
    )
    lifespan.add_argument("--seed", type=int, default=0, help="seed for cage bootstrap")
    lifespan.add_argument(
        "--output", type=Path, default=None, help="write report here instead of stdout"
    )

    reprogramming = commands.add_parser(
        "reprogramming",
        help="split a clock change into dedifferentiation and retained rejuvenation",
    )
    reprogramming.add_argument(
        "--methylation", type=Path, required=True, help="CpG-by-sample CSV of beta values"
    )
    reprogramming.add_argument(
        "--samples",
        type=Path,
        required=True,
        help="sample sheet CSV: sample, role, unit, pair, duration, replicate_group",
    )
    reprogramming.add_argument(
        "--clock",
        action="append",
        default=None,
        help="name=path[:intercept[:transform]] coefficient CSV, repeatable",
    )
    reprogramming.add_argument(
        "--fit-clock",
        action="store_true",
        help="fit a clock on the sheet's 'reference' rows (which need an 'age' column) and "
        "report what it can resolve; use when no published clock covers the platform",
    )
    reprogramming.add_argument(
        "--fit-clock-name", default="fitted clock", help="name for the fitted clock"
    )
    reprogramming.add_argument(
        "--fit-clock-folds", type=int, default=5, help="outer folds over individuals"
    )
    reprogramming.add_argument(
        "--window",
        type=float,
        nargs=2,
        default=None,
        metavar=("LOW", "HIGH"),
        help="the age band the study sits in; defaults to the reference ages' full range",
    )
    reprogramming.add_argument("--title", default="partial reprogramming", help="report title")
    reprogramming.add_argument("--max-axis-progress", type=float, default=0.1)
    reprogramming.add_argument("--arrays-per-profile", type=int, default=1)
    reprogramming.add_argument("--target-retained-years", type=float, default=-10.0)
    reprogramming.add_argument(
        "--output", type=Path, default=None, help="write report here instead of stdout"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line."""
    args = build_parser().parse_args(argv)
    builders = {"lifespan": lifespan_report, "reprogramming": reprogramming_report}
    try:
        report = builders[args.command](args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.output is None:
        print(report, end="")
    else:
        args.output.write_text(report, encoding="utf-8")
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
