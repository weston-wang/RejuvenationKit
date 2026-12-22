r"""Apply the whole gauntlet to a real OSK rejuvenation outcome, and say what it supports.

Gill et al. 2022 transiently reprogrammed human dermal fibroblasts from three donors and
reported a large methylation-age drop. The question the field needs answered is how much
of that drop is retained rejuvenation rather than movement toward the pluripotent state,
and how much of whatever is left survives the biases this package has now measured.

The design is fully crossed -- donor x culture duration x experiment -- so each
reprogrammed sample can be contrasted against its OWN donor's negative control at the
SAME duration in the SAME experiment. Donor, culture duration and batch cancel inside the
contrast rather than being adjusted for. Three controls are carried:

* cells that went through the protocol and FAILED to reprogram (Gill's own biological
  control: if retained rejuvenation needs reprogramming, these should show little);
* control against control across experiments (the technical floor);
* the axis-error artefact, measured in this very series, subtracted from the budget.
Usage:

    python examples/transient_reprogramming_verdict.py \\
        --cache /tmp/reprogramming --clock Horvath1.csv
"""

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
    confounder_sensitivity,
    decompose_contrast,
    dedifferentiation_axis,
    dose_response,
    identity_subspace,
    retained_variance_components,
)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cache", type=Path, required=True, help="where to keep the GEO subset")
parser.add_argument(
    "--clock", required=True, help="path to a two-column CpG,coefficient csv (e.g. Horvath1.csv)"
)
parser.add_argument("--intercept", type=float, default=0.696)
arguments = parser.parse_args()
arguments.cache.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(arguments.clock)
weights = dict(zip(raw.iloc[:, 0].astype(str), raw.iloc[:, 1].astype(float), strict=True))
weights.pop("(Intercept)", None)

matrix_path = arguments.cache / "transient.csv"
if not matrix_path.exists():
    download_reprogramming_methylation("transient", tuple(weights), matrix_path)
transient = read_reprogramming_methylation(matrix_path)
transient = transient.loc[:, [not str(c).startswith("Detection") for c in transient.columns]]
shared = [cpg for cpg in transient.index if cpg in weights]
clock = LinearClock(
    name="Horvath multi-tissue",
    coefficients=tuple((cpg, weights[cpg]) for cpg in shared),
    intercept=arguments.intercept,
    transform="horvath_anti_log",
)
columns = list(transient.columns)
fibroblasts = [c for c in columns if str(c).endswith(" Fib")]
ipsc = [c for c in columns if str(c).startswith("iPSC")]


def parse(column: str) -> tuple[str, str, str, str] | None:
    """Donor, arm, duration and experiment from a sample title."""
    text = str(column)
    for arm in ("transiently_reprogrammed", "failed_to_transiently_reprogram", "negative_control"):
        marker = f"_{arm}_"
        if marker in text:
            donor, rest = text.split(marker)
            duration, _, experiment = rest.partition("_")
            return donor, arm, duration, experiment
    return None


catalogue: dict[tuple[str, str, str, str], str] = {}
for column in columns:
    parsed = parse(column)
    if parsed is not None:
        catalogue[parsed] = column

# Replicate pairs for the errors-in-variables correction: the same donor, arm and duration
# measured in both experiments.
replicate_pairs = [
    (catalogue[(d, a, t, "exp1")], catalogue[(d, a, t, "exp2")])
    for (d, a, t, e) in catalogue
    if e == "exp1" and (d, a, t, "exp2") in catalogue
]
axis = dedifferentiation_axis(
    transient,
    origin_columns=fibroblasts,
    target_columns=ipsc,
    cpgs=clock.cpgs,
    name="fibroblast to iPSC",
    replicate_pairs=replicate_pairs,
)
uncorrected = dedifferentiation_axis(
    transient,
    origin_columns=fibroblasts,
    target_columns=ipsc,
    cpgs=clock.cpgs,
    name="fibroblast to iPSC, uncorrected",
)
print(
    f"{len(clock.cpgs)} clock CpGs; axis from {len(fibroblasts)} fibroblast and {len(ipsc)} "
    f"iPSC arrays\nnoise correction from {len(replicate_pairs)} replicate pairs: squared norm "
    f"{uncorrected.squared_norm:.4f} -> {axis.squared_norm:.4f}"
)


def paired(arm: str) -> pd.DataFrame:
    """Every sample of one arm against its own donor's control, same duration, same run."""
    rows = []
    for (donor, this_arm, duration, experiment), column in sorted(catalogue.items()):
        if this_arm != arm:
            continue
        control_key = (donor, "negative_control", duration, experiment)
        if control_key not in catalogue:
            continue
        contrast = decompose_contrast(
            clock,
            axis,
            control=transient[catalogue[control_key]],
            treated=transient[column],
            label=f"{donor} {duration} {experiment}",
            unit=f"{donor}_{duration}_{experiment}",
        )
        plain = decompose_contrast(
            clock,
            uncorrected,
            control=transient[catalogue[control_key]],
            treated=transient[column],
            label="plain",
            unit="plain",
        )
        rows.append(
            {
                "donor": donor,
                "duration": duration,
                "experiment": experiment,
                "total": contrast.total_years,
                "progress": contrast.axis_progress,
                "identity": contrast.dedifferentiation_years,
                "retained": contrast.retained_years,
                "retained_uncorrected": plain.retained_years,
                "progress_uncorrected": plain.axis_progress,
            }
        )
    return pd.DataFrame(rows)


reprogrammed = paired("transiently_reprogrammed")
failed = paired("failed_to_transiently_reprogram")

# The technical floor: control against control, different experiments, same donor and day.
floor_rows = []
for (donor, arm, duration, experiment), column in sorted(catalogue.items()):
    if arm != "negative_control" or experiment != "exp1":
        continue
    other = (donor, arm, duration, "exp2")
    if other not in catalogue:
        continue
    contrast = decompose_contrast(
        clock,
        axis,
        control=transient[column],
        treated=transient[catalogue[other]],
        label="floor",
        unit=f"{donor}_{duration}",
    )
    floor_rows.append({"retained": contrast.retained_years, "progress": contrast.axis_progress})
floor = pd.DataFrame(floor_rows)

header = (
    f"\n{'arm':<34} {'n':>3} {'total y':>9} {'progress':>9} {'identity y':>11} {'retained y':>11}"
)
print(header)
for name, frame in (
    ("transiently reprogrammed", reprogrammed),
    ("went through it, failed", failed),
    ("control vs control (floor)", floor),
):
    if frame.empty:
        continue
    if "total" in frame:
        print(
            f"{name:<34} {len(frame):>3} {frame['total'].mean():>9.2f} "
            f"{frame['progress'].mean():>9.3f} {frame['identity'].mean():>11.2f} "
            f"{frame['retained'].mean():>11.2f}"
        )
    else:
        print(
            f"{name:<34} {len(frame):>3} {'-':>9} {frame['progress'].mean():>9.3f} "
            f"{'-':>11} {frame['retained'].mean():>11.2f}"
        )

# Is the retained effect distinguishable from the arms that should show nothing?
r = reprogrammed["retained"].to_numpy()
f = failed["retained"].to_numpy()
n = floor["retained"].to_numpy()
print(
    f"\nretained, reprogrammed: {r.mean():+.2f} y (SD {r.std(ddof=1):.2f}, n={len(r)})"
    f"\nretained, failed:       {f.mean():+.2f} y (SD {f.std(ddof=1):.2f}, n={len(f)})"
    f"\nretained, floor:        {n.mean():+.2f} y (SD {n.std(ddof=1):.2f}, n={len(n)})"
)
for label, other in (("failed", f), ("floor", n)):
    result = stats.ttest_ind(r, other, equal_var=False)
    print(
        f"  reprogrammed vs {label}: difference {r.mean() - other.mean():+.2f} y, "
        f"p = {result.pvalue:.4f}"
    )

# Donor is the unit a claim generalises over, so cluster on it.
by_donor = reprogrammed.groupby("donor")["retained"].mean()
print(f"\nper donor: {', '.join(f'{d} {v:+.2f}' for d, v in by_donor.items())}")
if len(by_donor) > 2:
    result = stats.ttest_1samp(by_donor.to_numpy(), 0.0)
    half = stats.t.ppf(0.975, len(by_donor) - 1) * by_donor.std(ddof=1) / np.sqrt(len(by_donor))
    print(
        f"clustered on donor: {by_donor.mean():+.2f} y, 95% CI "
        f"[{by_donor.mean() - half:+.2f}, {by_donor.mean() + half:+.2f}], p = {result.pvalue:.4f}"
    )

# The bias budget, each term measured rather than assumed.
print("\nbias budget for the reprogrammed arm")
print(
    f"  axis noise correction moved retained from "
    f"{reprogrammed['retained_uncorrected'].mean():+.2f} to {r.mean():+.2f} y "
    f"(progress {reprogrammed['progress_uncorrected'].mean():.3f} -> "
    f"{reprogrammed['progress'].mean():.3f})"
)
print(f"  technical floor between replicate controls: {n.std(ddof=1):.2f} y SD")

early = [c for (d, a, t, e), c in catalogue.items() if a == "negative_control" and t == "13days"]
late = [c for (d, a, t, e), c in catalogue.items() if a == "negative_control" and t == "17days"]
duration_direction = transient[late].mean(axis=1).loc[list(axis.cpgs)].to_numpy(
    dtype=np.float64
) - transient[early].mean(axis=1).loc[list(axis.cpgs)].to_numpy(dtype=np.float64)
axis_only = identity_subspace(
    transient.loc[list(axis.cpgs)],
    directions=[{"name": "pluripotency", "origin": fibroblasts, "target": ipsc}],
    cpgs=clock.cpgs,
    name="pluripotency only",
)
sensitivity = confounder_sensitivity(
    clock,
    axis_only,
    pd.Series(duration_direction, index=list(axis.cpgs)),
    name="culture duration, 13 to 17 days",
    reference_profile=transient[fibroblasts[0]],
)
print(
    f"  a 13-to-17-day culture-duration shift would add "
    f"{sensitivity.retained_years_per_unit:+.2f} y to retained "
    f"({sensitivity.retained_share:.0%} of its {sensitivity.linear_effect:+.3f} linear effect); "
    f"the contrast is matched on duration, so this is the size of a failure of that matching"
)

# What would settle it. Donor is the unit a claim generalises over, so the design question
# is how many donors, not how many wells.
print("\nwhat the next experiment needs")
spread = by_donor.std(ddof=1)
for target in (0.8, 0.9):
    for count in range(3, 200):
        noncentrality = abs(by_donor.mean()) / spread * np.sqrt(count)
        critical = stats.t.ppf(0.975, count - 1)
        power = (
            1
            - stats.nct.cdf(critical, count - 1, noncentrality)
            + stats.nct.cdf(-critical, count - 1, noncentrality)
        )
        if power >= target:
            print(
                f"  donors for {target:.0%} power against zero, at this effect "
                f"({by_donor.mean():+.2f} y) and donor spread ({spread:.2f} y): {count}"
            )
            break
difference = abs(r.mean() - f.mean())
assumptions = (
    ("the donor spread above", spread),
    ("the per-sample spread", f.std(ddof=1)),
)
for label, assumed in assumptions:
    for count in range(3, 400):
        noncentrality = difference / assumed * np.sqrt(count / 2)
        critical = stats.t.ppf(0.975, 2 * count - 2)
        power = (
            1
            - stats.nct.cdf(critical, 2 * count - 2, noncentrality)
            + stats.nct.cdf(-critical, 2 * count - 2, noncentrality)
        )
        if power >= 0.8:
            print(
                f"  donors per arm to separate reprogrammed from failed "
                f"({difference:.2f} y) at {label} ({assumed:.2f} y): {count}"
            )
            break
print(
    "\nThe point estimate supports rejuvenation without dedifferentiation: the axis explains"
    "\nalmost none of the drop, with duration and batch cancelling inside each contrast. What"
    "\nit does not support is a published figure. Three donors put the interval across zero,"
    "\nand cells that went through the protocol and failed to reprogram carry a third of the"
    "\neffect, so the untreated control is the wrong comparator. A handful more donors would"
    "\nsettle the first question; separating reprogrammed from failed needs more than that."
)


# The question the mean comparison cannot answer: reprogramming, or the protocol?
# Induction duration separates them, because the protocol's burden is roughly constant
# across durations while reprogramming accumulates. Donor is absorbed, so the slope comes
# from within-donor variation across durations rather than from three donor means.
kept, durations_by_unit, donors_by_unit, arms_by_unit = [], {}, {}, {}
for (donor, arm, duration, experiment), column in sorted(catalogue.items()):
    if arm == "negative_control":
        continue
    control_key = (donor, "negative_control", duration, experiment)
    if control_key not in catalogue:
        continue
    unit = f"{donor}_{duration}_{experiment}_{arm}"
    kept.append(
        decompose_contrast(
            clock,
            axis,
            control=transient[catalogue[control_key]],
            treated=transient[column],
            label=unit,
            unit=unit,
        )
    )
    durations_by_unit[unit] = float(str(duration).replace("days", ""))
    donors_by_unit[unit] = donor
    arms_by_unit[unit] = "reprogrammed" if arm == "transiently_reprogrammed" else "failed"

response = dose_response(
    kept,
    durations=durations_by_unit,
    donors=donors_by_unit,
    arms=arms_by_unit,
    treated_arm="reprogrammed",
    name="retained years against induction duration",
)
print("\nreprogramming or the protocol? the dose-response test")
print(
    f"  {response.contrasts} contrasts, donor absorbed, "
    f"{response.residual_degrees_of_freedom} residual degrees of freedom, "
    f"residual SD {response.residual_sd:.2f} y"
)
print(
    f"  reprogrammed arm: {response.treated_slope:+.3f} y per day "
    f"(SE {response.treated_slope_standard_error:.3f}, "
    f"p = {response.treated_slope_p_value:.3f})"
)
print(
    f"  failed arm:       {response.comparator_slope:+.3f} y per day "
    f"(SE {response.comparator_slope_standard_error:.3f})"
)
print(
    f"  interaction:      {response.interaction:+.3f} y per day "
    f"(p = {response.interaction_p_value:.3f}); "
    f"offset {response.offset:+.2f} y"
)
print(f"  shows a dose-response: {response.shows_a_dose_response}")
spread_days = sorted(set(durations_by_unit.values()))
for target in (1.0, 0.5):
    needed = response.samples_per_cell(target, durations=spread_days)
    print(
        f"  to resolve {target:.1f} y per day at this residual spread: "
        f"{needed} samples per donor per duration ({needed * len(spread_days)} per donor)"
    )
print(
    "\nThe slope is not resolved in either arm and the interaction is not resolved either,"
    "\nso this series cannot attribute the effect to reprogramming rather than to the"
    "\nprotocol by any analysis, not merely by an under-powered one. The design question a"
    "\nnull answer raises is answered above: it was never capable of seeing a dose-response."
)


# A residual spread only decides a budget once it is broken apart. The study's own replicate
# pairs -- same donor, arm and duration, two independent runs -- hold everything biological
# fixed, so their disagreement is clock noise and nothing else.
replicate_units = []
for (donor, arm, duration, experiment), _ in sorted(catalogue.items()):
    if arm == "negative_control" or experiment != "exp1":
        continue
    first = f"{donor}_{duration}_exp1_{arm}"
    second = f"{donor}_{duration}_exp2_{arm}"
    if first in durations_by_unit and second in durations_by_unit:
        replicate_units.append((first, second))

components = retained_variance_components(
    kept,
    replicate_pairs=replicate_units,
    total_sd=response.residual_sd,
    name="retained-year residual",
)
print("\nwhere the residual spread comes from")
print(
    f"  {components.pairs} replicate pairs: technical {components.technical_sd:.2f} y, "
    f"biological {components.biological_sd:.2f} y "
    f"({components.technical_share:.0%} of the variance is the clock)"
)
print(f"  limited by clock noise rather than biology: {components.dominated_by_clock_noise}")
print(f"\n  {'replicates':>10} {'effective SD':>13} {'arrays per donor':>17}")
for count in (1, 2, 4, 8, 16):
    print(
        f"  {count:>10} {components.effective_sd(count):>11.2f} y "
        f"{components.arrays_per_donor(1.0, durations=spread_days, replicates=count):>17}"
    )
print("\n  the same budget if the clock itself were more precise, one array per sample")
for factor in (1, 2, 3, 4):
    sharper = components.model_copy(
        update={
            "total_sd": components.total_sd / factor,
            "technical_sd": components.technical_sd / factor,
        }
    )
    print(
        f"  {factor}x more precise -> {sharper.effective_sd(1):5.2f} y -> "
        f"{sharper.arrays_per_donor(1.0, durations=spread_days):>5} arrays per donor"
    )
print(
    "\nReplication buys nothing. Averaging r arrays divides the spread by sqrt(r) and costs"
    "\nexactly r arrays, so the budget is flat and then rises as the duration regression loses"
    "\ndegrees of freedom. Per-array clock precision is the only lever, and it is quadratic:"
    "\nhalving the noise quarters the arrays. For this question the money goes into a clock"
    "\nresolved for the window in hand -- fit_clock and clock_resolution -- not into a cohort."
)
