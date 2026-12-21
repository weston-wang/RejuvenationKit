"""Command-line entry points for analyses that need no Python.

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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line."""
    args = build_parser().parse_args(argv)
    try:
        report = lifespan_report(args)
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
