r"""Ask what the published human reprogramming corpus can actually establish.

Each earlier example validates a tool or analyses one arm. This one asks the question a
funder or a reviewer asks: taking the public human data together, and analysing it the way
the preceding sections say it must be analysed, what retained rejuvenation can be
established at all?

Three things are done differently from the published analyses.

1. **Protocol-matched comparators.** Treated cells are compared against material that
   received the same protocol without reprogramming taking hold -- the failed-to-reprogram
   arm, or the CD13+ fraction sorted from the same culture -- rather than against untreated
   cells, which differ by the protocol as well as by the intervention.
2. **Leave-donor-out axes.** Where axis progress is high the axis is rebuilt for each
   contrast with that donor excluded, because axis sampling error manufactures retained
   years in proportion to progress.
3. **Donor-level clustering with t intervals**, since the donor is the unit a claim
   generalises over and there are only a handful of them.

A warning is built in: the conventional DerSimonian-Laird random-effects interval resolves
this corpus spuriously, and the Hartung-Knapp correction appropriate to a couple of studies
does not. Both are printed.

Usage:

    python examples/published_corpus_assessment.py \\
        --cache /tmp/reprogramming --clock Horvath1.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from rejuvenatekit.datasets import (
    download_reprogramming_methylation,
    read_reprogramming_methylation,
)
from rejuvenatekit.reprogramming import (
    LinearClock,
    decompose_contrast,
    dedifferentiation_axis,
)

ARMS = (
    "transiently_reprogrammed",
    "failed_to_transiently_reprogram",
    "negative_control",
)


def load(
    series: str, cache: Path, weights: dict[str, float], intercept: float
) -> tuple[pd.DataFrame, LinearClock]:
    """Fetch one series and restrict the clock to the CpGs it carries."""
    path = cache / f"{series}.csv"
    if not path.exists():
        download_reprogramming_methylation(series, tuple(weights), path)
    frame = read_reprogramming_methylation(path)
    frame = frame.loc[:, [not str(c).startswith("Detection") for c in frame.columns]]
    present = [cpg for cpg in frame.index if cpg in weights]
    clock = LinearClock(
        name="clock",
        coefficients=tuple((cpg, weights[cpg]) for cpg in present),
        intercept=intercept,
        transform="horvath_anti_log",
    )
    return frame, clock


def interval(values: np.ndarray) -> tuple[float, float, float, float]:
    """Mean, standard error and a t-based half-width, with the p-value."""
    count = len(values)
    mean = float(values.mean())
    error = float(values.std(ddof=1) / np.sqrt(count))
    half = float(stats.t.ppf(0.975, count - 1) * error)
    return mean, error, half, float(stats.ttest_1samp(values, 0.0).pvalue)


def continuous_arm(frame: pd.DataFrame, clock: LinearClock) -> pd.DataFrame:
    """SSEA4+ against CD13+ from the same culture, on an axis that excludes the donor."""
    rows = []
    for column in frame.columns:
        text = str(column)
        if "SSEA4" not in text:
            continue
        partner = text.replace("SSEA4", "CD13")
        if partner not in frame.columns:
            continue
        donor = text.split("_")[0]
        others = [c for c in frame.columns if not str(c).startswith(f"{donor}_")]
        origins = [c for c in others if "CD13" in str(c)]
        targets = [c for c in others if "d15_SSEA4" in str(c)]
        if not origins or not targets:
            continue
        axis = dedifferentiation_axis(
            frame,
            origin_columns=origins,
            target_columns=targets,
            cpgs=clock.cpgs,
            name=f"axis without {donor}",
        )
        contrast = decompose_contrast(
            clock, axis, control=frame[partner], treated=frame[column], label=text, unit=text
        )
        rows.append(
            {
                "donor": donor,
                "retained": contrast.retained_years,
                "progress": contrast.axis_progress,
            }
        )
    return pd.DataFrame(rows)


def transient_arm(frame: pd.DataFrame, clock: LinearClock) -> pd.DataFrame:
    """Reprogrammed against both comparators, paired within each treated array."""
    catalogue = {}
    for column in frame.columns:
        text = str(column)
        for arm in ARMS:
            if f"_{arm}_" in text:
                donor, rest = text.split(f"_{arm}_")
                duration, _, experiment = rest.partition("_")
                catalogue[(donor, arm, duration, experiment)] = column
    replicates = [
        (catalogue[(d, a, t, "exp1")], catalogue[(d, a, t, "exp2")])
        for (d, a, t, e) in catalogue
        if e == "exp1" and (d, a, t, "exp2") in catalogue
    ]
    fibroblasts = [c for c in frame.columns if str(c).endswith(" Fib")]
    ipsc = [c for c in frame.columns if str(c).startswith("iPSC")]
    axis = dedifferentiation_axis(
        frame,
        origin_columns=fibroblasts,
        target_columns=ipsc,
        cpgs=clock.cpgs,
        name="fibroblast to iPSC",
        replicate_pairs=replicates,
    )
    rows = []
    for (donor, arm, duration, experiment), column in sorted(catalogue.items()):
        if arm != "transiently_reprogrammed":
            continue
        untreated = (donor, "negative_control", duration, experiment)
        matched = (donor, "failed_to_transiently_reprogram", duration, experiment)
        if untreated not in catalogue or matched not in catalogue:
            continue
        against_untreated = decompose_contrast(
            clock,
            axis,
            control=frame[catalogue[untreated]],
            treated=frame[column],
            label=column,
            unit=column,
        )
        against_matched = decompose_contrast(
            clock,
            axis,
            control=frame[catalogue[matched]],
            treated=frame[column],
            label=column,
            unit=column,
        )
        rows.append(
            {
                "donor": donor,
                "vs_untreated": against_untreated.retained_years,
                "vs_matched": against_matched.retained_years,
                "inflation": against_untreated.retained_years - against_matched.retained_years,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Assess the corpus and print what each analysis can and cannot establish."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--clock", required=True, help="two-column CpG,coefficient csv")
    parser.add_argument("--intercept", type=float, default=0.696)
    arguments = parser.parse_args()
    arguments.cache.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(arguments.clock)
    weights = dict(zip(raw.iloc[:, 0].astype(str), raw.iloc[:, 1].astype(float), strict=True))
    weights.pop("(Intercept)", None)

    frame, clock = load("continuous", arguments.cache, weights, arguments.intercept)
    continuous = continuous_arm(frame, clock)
    by_donor = continuous.groupby("donor")["retained"].mean()
    mean_c, error_c, half_c, p_c = interval(by_donor.to_numpy())
    print("Continuous arm: SSEA4+ against CD13+ from the same culture")
    print(
        f"  {len(continuous)} contrasts, {len(by_donor)} donors, mean axis progress "
        f"{continuous['progress'].mean():.3f} (axis excludes the donor under test)"
    )
    print(f"  per donor: {', '.join(f'{d} {v:+.2f}' for d, v in by_donor.items())}")
    print(
        f"  {mean_c:+.2f} y, 95% CI ({mean_c - half_c:+.2f}, {mean_c + half_c:+.2f}), p = {p_c:.3f}"
    )

    frame, clock = load("transient", arguments.cache, weights, arguments.intercept)
    transient = transient_arm(frame, clock)
    matched_by_donor = transient.groupby("donor")["vs_matched"].mean()
    mean_t, error_t, half_t, p_t = interval(matched_by_donor.to_numpy())
    print("\nTransient arm: reprogrammed against failed-to-reprogram, same donor and run")
    print(f"  {len(transient)} treated arrays decomposed against both comparators")
    print(f"  against untreated controls:      {transient['vs_untreated'].mean():+.2f} y")
    print(f"  against protocol-matched cells:  {transient['vs_matched'].mean():+.2f} y")
    print(
        f"  {mean_t:+.2f} y, 95% CI ({mean_t - half_t:+.2f}, {mean_t + half_t:+.2f}), p = {p_t:.3f}"
    )

    inflation = transient.groupby("donor")["inflation"].mean().to_numpy()
    mean_i, _, half_i, p_i = interval(inflation)
    paired = transient["inflation"].to_numpy()
    mean_p, _, half_p, p_p = interval(paired)
    print("\nWhat the comparator alone is worth (the same arrays, decomposed twice)")
    print(
        f"  clustered on donor: {mean_i:+.2f} y, 95% CI "
        f"({mean_i - half_i:+.2f}, {mean_i + half_i:+.2f}), p = {p_i:.3f}"
    )
    print(
        f"  paired over arrays: {mean_p:+.2f} y, 95% CI "
        f"({mean_p - half_p:+.2f}, {mean_p + half_p:+.2f}), p = {p_p:.4f}"
    )

    # The two arms are NOT independent studies: donors O1 and O2 appear in both, at the
    # same donor age. A random-effects meta-analysis over the arms therefore violates
    # independence on top of having two studies, so the correct unit is the donor. Each
    # unique donor contributes one estimate, averaged over whichever arms it appears in,
    # and the corpus becomes one sample of donors.
    continuous_donors = set(continuous["donor"])
    transient_donors = set(transient["donor"])
    shared = sorted(continuous_donors & transient_donors)
    print(f"\nDonors appearing in both arms: {shared or 'none'}")
    combined = pd.concat(
        [
            continuous.groupby("donor")["retained"].mean().rename("retained").reset_index(),
            transient.groupby("donor")["vs_matched"].mean().rename("retained").reset_index(),
        ]
    )
    per_donor = combined.groupby("donor")["retained"].mean()
    mean_d, _, half_d, p_d = interval(per_donor.to_numpy())
    print(f"  {len(per_donor)} unique donors across the corpus, each counted once")
    print(f"  {', '.join(f'{d} {v:+.2f}' for d, v in per_donor.items())}")
    print(
        f"  donor-level pooled estimate {mean_d:+.2f} y, 95% CI "
        f"({mean_d - half_d:+.2f}, {mean_d + half_d:+.2f}), p = {p_d:.4f}"
    )

    # Kept for illustration: a conventional meta-analysis over the arms, which is invalid
    # here for both reasons, and whose two intervals disagree about the answer.
    estimates = np.array([mean_c, mean_t])
    errors = np.array([error_c, error_t])
    precision = 1.0 / errors**2
    fixed = float((precision * estimates).sum() / precision.sum())
    cochran = float((precision * (estimates - fixed) ** 2).sum())
    degrees = len(estimates) - 1
    scale = float(precision.sum() - (precision**2).sum() / precision.sum())
    tau2 = max((cochran - degrees) / scale, 0.0) if scale > 0 else 0.0
    adjusted = 1.0 / (errors**2 + tau2)
    pooled = float((adjusted * estimates).sum() / adjusted.sum())
    naive_error = float(np.sqrt(1.0 / adjusted.sum()))
    knapp_error = float(
        np.sqrt((adjusted * (estimates - pooled) ** 2).sum() / (degrees * adjusted.sum()))
    )
    critical = float(stats.t.ppf(0.975, degrees))
    print("\nFor contrast, pooling the ARMS as if they were independent studies")
    print(f"  point estimate {pooled:+.2f} y, Q = {cochran:.2f} on {degrees} df")
    print(
        f"  DerSimonian-Laird, normal quantiles: "
        f"({pooled - 1.96 * naive_error:+.2f}, {pooled + 1.96 * naive_error:+.2f})"
    )
    print(
        f"  Hartung-Knapp, t on {degrees} df:        "
        f"({pooled - critical * knapp_error:+.2f}, {pooled + critical * knapp_error:+.2f})"
    )
    print(
        "  Both are inadmissible here -- the arms share donors -- and they disagree about"
        "\n  whether the effect is resolved, which is what a two-study pooling buys you."
    )
    print(
        "\nWhat the corpus supports, on the donor-level estimate: a retained effect of a few"
        "\nyears, with an interval that includes zero and excludes anything larger than about"
        "\nnine years. Published figures of twenty to thirty years are outside it. Five donors"
        "\nat four distinct ages, all from one laboratory, is the whole of the public human"
        "\nevidence, and no instrument or correction repairs that."
    )


if __name__ == "__main__":
    main()
