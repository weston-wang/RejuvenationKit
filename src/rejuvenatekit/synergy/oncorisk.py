"""Cancer-risk layer: what an intervention does to a dog's chance of dying of cancer.

The rest of the synergy model scores lifespan benefit and organ harm. Neither answers the
question an owner actually asks before starting rapamycin or any other proliferation-active
agent: *does this make cancer more likely or less likely, and by how much?* Organ-toxicity
margins cannot answer it, because cancer is not a threshold toxicity. It is the outcome of a
stochastic process with a long latency, so a drug changes it by changing a rate, not by
crossing a dose.

This module therefore models carcinogenesis explicitly, as a two-stage clonal-expansion
process (Moolgavkar-Venzon-Knudson), and lets an agent act on four rates:

``initiation``
    The rate at which a normal stem cell acquires the first driver lesion. Genotoxicity,
    oxidative DNA damage and the repair capacity that opposes them act here.
``promotion``
    The division rate of an already-initiated clone. Growth signalling acts here: mTORC1,
    IGF-1, insulin, inflammatory NF-kB signalling, adiposity.
``clearance``
    The rate at which initiated cells are lost - apoptosis, autophagic culling, senescent
    removal, and immune surveillance. Immunosuppression acts here, and so does autophagy
    induction, in opposite directions.
``conversion``
    The rate at which a cell inside an expanded clone becomes frankly malignant.

The structure matters more than any single coefficient, for three reasons.

1.  **Initiation and promotion are not interchangeable in an old dog.** A seven-year-old dog
    already carries initiated clones - clinically detectable occult malignancy runs about
    2.7% at that age and one organ alone (pituitary) shows neoplasia in 14% of middle-aged
    dogs at necropsy. An agent that lowers initiation has almost nothing left to prevent; an
    agent that changes promotion or clearance acts on what is already there, and acts within
    months. A model that collapses cancer risk into a single scalar cannot express that, and
    will mis-rank every agent whose effect sits on one side of the split.

2.  **Promotion has leverage.** In an initiated clone the division rate and the loss rate
    very nearly cancel; the net expansion rate is their small difference. A few per cent
    change in either therefore moves net expansion by a large fraction. This is why
    anti-proliferative agents can shift cancer timing strongly while barely touching
    anything else, and it is also the model's most sensitive assumption, so the gross
    division rate ``lam_per_year`` is exposed as a swept parameter rather than buried.

3.  **The same drug can act on promotion and clearance with opposite signs.** Rapamycin is
    the case in point: mTORC1 inhibition lowers promotion, while immunosuppression lowers
    clearance. Which one wins is a function of the *dosing schedule*, not of the drug, since
    the two effects have different exposure requirements. Collapsing them loses the only
    thing that distinguishes weekly from daily dosing.

The hazard is obtained by solving the backward (Riccati) equation for the probability that a
single initiated cell leaves no malignant descendant, which handles the piecewise-constant
parameters produced by starting a drug at a given age without any closed-form approximation.

Baseline calibration is per dog, not global. For a dog of weight ``W`` the baseline is solved
so that two published relations hold exactly:

* median all-cause survival equals ``T = 13.3 - 0.08 * W`` years, and
* the cancer share of deaths equals ``A4 * W * T ** 4``,

both from Nunney (2024), whose multistage fit across 146 breeds selected four rate-limiting
stages and linear scaling with body weight. The resulting cancer hazard is then checked
against the independent Agria estimate of its slope (a doubling time near 1.7 years between
ages 5 and 10). Fitting the level and the size dependence from one source and checking the
slope against another is deliberate: it keeps the baseline from being tuned to the answer.

What this module does not do: it does not predict which tumour type, it does not model
metastasis or treatment, and it has no canine cancer-incidence data under any of these agents
to validate against, because none exists. The output is a rate model with stated parameters,
not a measurement.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

__all__ = [
    "CHANNELS",
    "AgentOncoEffect",
    "CancerRiskResult",
    "CarcinogenesisParams",
    "Channel",
    "DogProfile",
    "ExposureProfile",
    "baseline_params",
    "cancer_risk",
    "channel_effects_from_targets",
    "derive_effects",
    "hazard_curve",
    "immune_clearance_effect",
    "lifetime_cancer_risk",
    "load_onco_knowledge",
    "node_channel_weights",
    "weekly_exposure_profile",
]

Channel = Literal["initiation", "promotion", "clearance", "conversion"]

CHANNELS: tuple[Channel, ...] = ("initiation", "promotion", "clearance", "conversion")

# Nunney (2024) R Soc Open Sci 11:231356, doi 10.1098/rsos.231356. Multistage fit across 146
# breeds and three independent mortality datasets: lifetime cancer-death share = A4 * W * T^4
# with T = 13.3 - 0.08 * W. A4 is the "ALL MEANS" value; the US/VMDB fit is 9.03e-7.
NUNNEY_A4 = 7.84e-7
NUNNEY_A4_US = 9.03e-7
NUNNEY_STAGES = 4

# Egenvall et al. (2005) Acta Vet Scand 46:121-36, doi 10.1186/1751-0147-46-121. Poisson
# log-linear tumour mortality in 353,125 insured Swedish dogs: log hazard rises 0.4006 per
# year of age, i.e. a doubling time of 1.73 years. Used as an independent CHECK on the fitted
# baseline slope, never as the fitted level (the Agria cohort is censored at age 10 and
# records a lower cancer share of deaths than necropsy or primary-care series).
AGRIA_CANCER_LOG_SLOPE = 0.4006
AGRIA_CANCER_SEX_SLOPE_FEMALE = 0.0551
AGRIA_CANCER_SEX_INTERCEPT_FEMALE = -0.2434

# Gompertz slope of the competing, non-cancer hazard, by adult body weight. Kraus et al.
# (2013) Am Nat 181:492-505 found Gompertz senescence to be the modal form across 74 breeds,
# with onset of senescence at 2.15 years and independent of size.
#
# These values come from the project's individual-dog model, which solves the non-cancer
# component's level and rate under three simultaneous conditions: half the dogs reach the
# breed median, the lifetime neoplastic share matches the size class, and the whole curve
# keeps the shape ratio of a control survival curve. They replace a flat 0.25 that this
# module previously assumed at every size, and they carry a fact that the flat value could
# not: the non-cancer hazard steepens sharply in giant breeds, from a doubling time near 2.9
# years at 5 kg to 1.8 years at 60 kg. Only the RATE is taken from there. The LEVEL is still
# fitted here, because that model's lifetime neoplastic shares rise monotonically to 53% in
# giant breeds while Nunney's fit and the Agria per-breed values both turn over above about
# 33 kg; see docs/oncorisk-model.md.
NONCANCER_GOMPERTZ_SLOPE_BY_WEIGHT: dict[float, float] = {
    5.0: 0.2427,
    10.0: 0.2365,
    20.0: 0.2191,
    30.0: 0.2223,
    45.0: 0.2804,
    60.0: 0.3816,
}
NONCANCER_GOMPERTZ_SLOPE = 0.25
SENESCENCE_ONSET_YEARS = 2.15

_KNOWLEDGE = Path(__file__).parent / "knowledge" / "oncogenic_channels.json"


def noncancer_slope(weight_kg: float) -> float:
    """Gompertz slope of the competing non-cancer hazard for a dog of this weight.

    Interpolated in log weight across :data:`NONCANCER_GOMPERTZ_SLOPE_BY_WEIGHT`, and held
    flat outside its range. The slope is not monotone in weight - it dips slightly through
    the 20 to 30 kg band before rising steeply in giant breeds - so interpolating rather than
    fitting a trend is deliberate.
    """
    weights = sorted(NONCANCER_GOMPERTZ_SLOPE_BY_WEIGHT)
    values = [NONCANCER_GOMPERTZ_SLOPE_BY_WEIGHT[w] for w in weights]
    return float(
        np.interp(
            math.log(max(weight_kg, 1e-3)),
            [math.log(w) for w in weights],
            values,
        )
    )


# --------------------------------------------------------------------------------------
# Dog and parameters
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DogProfile:
    """The individual dog the risk is computed for.

    Every field changes the answer, and several change it more than the choice of agent
    does, which is the point of carrying them explicitly rather than reporting a
    population average.

    Parameters
    ----------
    weight_kg:
        Adult body weight. Enters twice: initiated-cell supply scales linearly with it
        (Nunney's within-species cell-number scaling, which the canine data support and
        which Peto's paradox does not apply to within a single gene pool), and it sets
        expected lifespan through ``T = 13.3 - 0.08 * W``.
    age_years:
        Chronological age at the start of the intervention.
    sex:
        ``"male"`` or ``"female"``. Carries the Agria age-by-sex interaction on tumour
        hazard, and a note that in mice the rapamycin lifespan response was larger in
        females partly because the same dose gave higher blood levels.
    breed_cancer_mrr:
        Breed multiplier on the *lifetime cancer share of deaths*, over and above what body
        size already predicts. Pass 1.0 for almost every breed: Nunney's fit found that size
        and expected lifespan alone explain the between-breed variation for 81 of 85 breeds,
        so the familiar Agria breed multipliers - 17 for the Bernese Mountain Dog, 0.3 for the
        Poodle - are mostly the size effect already carried by ``weight_kg`` and passing them
        raw would count it twice. Raise it only for the breeds Nunney found above its
        prediction band: flat-coated retriever, Scottish terrier, Bernese Mountain Dog,
        bullmastiff.
    biological_age_offset_years:
        Positive if the dog is biologically older than its birth date, negative if younger.
        Added to chronological age when evaluating both hazards, because an epigenetic
        clock or the ordinary markers (muscle mass, renal values, cardiac size) place a dog
        on the curve better than its birthday does.
    conditions:
        Named comorbidities. ``"hyperglycaemia"`` and ``"diabetes"`` raise promotion through
        the insulin/IGF-1 arm and also mark a dog in which mTOR inhibition's metabolic cost
        is more likely to be paid. ``"chronic_infection"`` and ``"immune_mediated_disease"``
        raise the weight carried by the immune-clearance term, so immunosuppression costs
        more. ``"proteinuria"`` and ``"renal_disease"`` do not act on cancer directly but
        are carried so the caller can see them.
    exposure_multiplier:
        Multiplies the blood exposure achieved at a given mg/kg. An ABCB1 (MDR1) loss
        variant or a co-administered CYP3A inhibitor raises it several-fold; a CYP3A
        inducer lowers it. This is the single largest lever on whether a weekly schedule
        stays in the mTORC1-only regime or crosses into sustained lymphocyte suppression.
    horizon_years:
        How far ahead to integrate. Defaults to ``13.3 - 0.08 * W`` plus six years, which is
        past the point where survival is negligible for every size band.

    """

    weight_kg: float
    age_years: float
    sex: Literal["male", "female"] = "male"
    breed_cancer_mrr: float = 1.0
    biological_age_offset_years: float = 0.0
    conditions: frozenset[str] = frozenset()
    exposure_multiplier: float = 1.0
    horizon_years: float | None = None

    def __post_init__(self) -> None:  # noqa: D105
        if self.weight_kg <= 0:
            raise ValueError("weight_kg must be positive")
        if self.age_years < 0:
            raise ValueError("age_years must not be negative")
        if self.breed_cancer_mrr <= 0:
            raise ValueError("breed_cancer_mrr must be positive")
        if self.exposure_multiplier <= 0:
            raise ValueError("exposure_multiplier must be positive")
        if self.sex not in ("male", "female"):
            raise ValueError("sex must be 'male' or 'female'")

    @property
    def expected_lifespan_years(self) -> float:
        """Breed-size expected median lifespan ``T`` from Nunney (2024)."""
        return max(4.0, 13.3 - 0.08 * self.weight_kg)

    @property
    def effective_age_years(self) -> float:
        """Chronological age shifted by the biological-age offset."""
        return max(0.0, self.age_years + self.biological_age_offset_years)

    @property
    def horizon(self) -> float:
        """Integration horizon in years."""
        if self.horizon_years is not None:
            return float(self.horizon_years)
        return self.expected_lifespan_years + 6.0

    @property
    def nunney_cancer_share(self) -> float:
        """Target lifetime cancer share of deaths for this weight, before breed scaling."""
        t = self.expected_lifespan_years
        share = NUNNEY_A4 * self.weight_kg * t**4 * self.breed_cancer_mrr
        return float(np.clip(share, 1e-4, 0.90))

    def promotion_comorbidity_effect(self) -> float:
        """Fractional increase in clone division rate from metabolic comorbidity.

        Hyperglycaemia and diabetes raise circulating insulin and IGF-1 availability, which
        feed the same PI3K/Akt/mTORC1 arm the model already uses for promotion. The size
        here is a modelling choice, not a measured canine effect, and is deliberately small
        relative to the drug effects it sits beside.
        """
        effect = 0.0
        if "diabetes" in self.conditions:
            effect += 0.04
        elif "hyperglycaemia" in self.conditions:
            effect += 0.02
        if "obesity" in self.conditions:
            effect += 0.02
        return effect

    def immune_clearance_weight(self) -> float:
        """How much of clone clearance is immune-mediated in this dog.

        Raised when the dog already has a strained immune compartment, because then the
        marginal cost of suppressing it is larger. The base value is the project default.
        """
        weight = 0.30
        if "chronic_infection" in self.conditions:
            weight += 0.10
        if "immune_mediated_disease" in self.conditions:
            weight += 0.10
        if self.age_years >= 10:
            weight += 0.05
        return min(weight, 0.60)


@dataclass(frozen=True)
class CarcinogenesisParams:
    """Rates of the two-stage clonal-expansion process, per year.

    Parameters
    ----------
    nu_per_year:
        Initiated cells arising per year in the whole animal, at ``t = 0``. Scales with body
        weight and breed multiplier. Fitted, not measured.
    lam_per_year:
        Gross division rate of an initiated cell. **The model's most sensitive parameter.**
        No canine value exists. The default of 3.0 is conservative; sweeping it to 10 or 30
        multiplies the leverage of any promotion effect roughly in proportion, because net
        clone expansion is the small difference ``lam - delta - mu2``.
    delta_per_year:
        Loss rate of an initiated cell: apoptosis, autophagic culling, senescent removal and
        immune clearance together. Derived from ``lam`` and the net expansion rate.
    mu2_per_year:
        Malignant conversion rate per initiated cell per year.
    net_growth_per_year:
        Net clone expansion ``lam - delta - mu2``. Set from the Agria cancer-hazard slope,
        since in this model the asymptotic log-hazard slope equals the net expansion rate.

    """

    nu_per_year: float
    lam_per_year: float = 3.0
    mu2_per_year: float = 1e-6
    net_growth_per_year: float = AGRIA_CANCER_LOG_SLOPE

    @property
    def delta_per_year(self) -> float:
        """Initiated-cell loss rate implied by the gross division and net growth rates."""
        return self.lam_per_year - self.net_growth_per_year - self.mu2_per_year

    def __post_init__(self) -> None:  # noqa: D105
        if self.nu_per_year <= 0:
            raise ValueError("nu_per_year must be positive")
        if self.lam_per_year <= self.net_growth_per_year:
            raise ValueError("lam_per_year must exceed the net growth rate")
        if self.mu2_per_year <= 0:
            raise ValueError("mu2_per_year must be positive")

    def apply(self, effects: Mapping[str, float]) -> CarcinogenesisParams:
        """Return the parameters with fractional channel effects applied.

        ``effects`` holds fractional changes: ``promotion`` multiplies the gross division
        rate, ``clearance`` multiplies the loss rate, ``initiation`` multiplies the
        initiated-cell supply, ``conversion`` multiplies the malignant conversion rate. A
        positive ``clearance`` means *more* clearance, so it lowers risk.
        """
        lam = self.lam_per_year * (1.0 + effects.get("promotion", 0.0))
        delta = self.delta_per_year * (1.0 + effects.get("clearance", 0.0))
        mu2 = self.mu2_per_year * (1.0 + effects.get("conversion", 0.0))
        nu = self.nu_per_year * (1.0 + effects.get("initiation", 0.0))
        lam = max(lam, 1e-6)
        delta = max(delta, 0.0)
        mu2 = max(mu2, 1e-12)
        net = lam - delta - mu2
        # Guard against a parameterisation that makes clones shrink so fast the process is
        # degenerate; the floor keeps the hazard finite and monotone.
        net = max(net, -0.9 * lam)
        return CarcinogenesisParams(
            nu_per_year=max(nu, 1e-12),
            lam_per_year=lam,
            mu2_per_year=mu2,
            net_growth_per_year=net,
        )


# --------------------------------------------------------------------------------------
# Hazard
# --------------------------------------------------------------------------------------


def _trapz(y: npt.NDArray[np.float64], dx: float) -> float:
    """Trapezoidal integral, under whichever name the installed NumPy provides."""
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, dx=dx))


def _clone_survival_backward(
    lam: npt.NDArray[np.float64],
    delta: npt.NDArray[np.float64],
    mu2: npt.NDArray[np.float64],
    dt: float,
) -> npt.NDArray[np.float64]:
    """Probability that an initiated cell born at step ``s`` leaves no malignancy by step ``k``.

    Solves the backward Riccati equation

        -dP/ds = lam(s) P^2 + delta(s) - (lam(s) + delta(s) + mu2(s)) P,   P(k, k) = 1

    backwards in ``s`` with Heun's method, for every end time ``k`` at once. The equation in
    ``s`` does not depend on ``k``, so one backward sweep updates the whole upper triangle as
    a single vector operation per step; the returned array is indexed ``[s, k]`` and is zero
    where ``s > k``.

    Solving backwards rather than using the time-homogeneous closed form is what lets an
    agent start part-way through life, with different rates before and after.
    """
    n = len(lam) - 1
    out = np.zeros((n + 1, n + 1), dtype=np.float64)
    cur = np.ones(n + 1, dtype=np.float64)
    out[n, n] = 1.0
    for s in range(n - 1, -1, -1):
        la, de, m2 = lam[s], delta[s], mu2[s]
        tot = la + de + m2
        # Only end times already past their own initial condition are integrated; index s
        # receives P(s, s) = 1 at this step and starts moving on the next one.
        view = cur[s + 1 :]
        k1 = -(la * view * view + de - tot * view)
        pred = np.clip(view - dt * k1, 0.0, 1.0)
        k2 = -(la * pred * pred + de - tot * pred)
        cur[s + 1 :] = np.clip(view - 0.5 * dt * (k1 + k2), 0.0, 1.0)
        cur[s] = 1.0
        out[s, s:] = cur[s:]
    return out


def hazard_curve(
    params: CarcinogenesisParams,
    *,
    horizon_years: float,
    steps_per_year: int = 12,
    effects_from_year: float | None = None,
    effects_until_year: float | None = None,
    effects: Mapping[str, float] | None = None,
    clones_at_birth: float = 0.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Cancer hazard per year on a grid from birth to ``horizon_years``.

    If ``effects`` and ``effects_from_year`` are given, the modified rates apply from that
    age onward and the baseline rates before it, which is how an intervention started in
    middle age is represented. ``effects_until_year`` closes the window again, for something
    that was given for a period and then stopped.

    ``clones_at_birth`` is a pool of initiated clones already present at age zero, rather
    than arriving at the steady supply rate. It is a count and not a rate, so it enters as a
    point mass rather than through the integral. It is what distinguishes a cancer with a
    large heritable component - canine lymphoma, where two chromosome 5 loci carry about 20%
    of B-cell risk and TRAF3 is deleteriously mutated in 36% of cases - from one that waits
    for a somatic first hit. A clone that is already expanding at birth reaches malignancy
    earlier without needing a faster growth rate, which is how lymphoma manages to kill two
    and a half years earlier than the average tumour while having a FLATTER age curve.

    This replaces an ``age_shift_years`` argument that was inert. It was written to start the
    clock earlier, but once the initiated-cell supply was made constant in age the process
    became time-homogeneous and shifting the age axis could not change anything: the shifted
    array was used only for its shape. Anything that read like an effect of it was coming
    from somewhere else.

    Returns ``(ages, hazard)``.
    """
    n = max(8, round(horizon_years * steps_per_year))
    dt = horizon_years / n
    ages = np.linspace(0.0, horizon_years, n + 1, dtype=np.float64)

    base = params
    mod = params.apply(effects) if effects else params

    on: npt.NDArray[np.bool_] = np.zeros(n + 1, dtype=bool)
    if effects and effects_from_year is not None:
        on = np.asarray(ages >= effects_from_year, dtype=bool)
        if effects_until_year is not None:
            # A course that was given for a while and then stopped. The clones that expanded
            # or were culled while it ran do not vanish when it stops, so the hazard does not
            # snap back to baseline - the residual is what a finite course is worth, and it is
            # much less than the same change applied for the rest of the dog's life.
            on &= np.asarray(ages <= effects_until_year, dtype=bool)

    lam = np.where(on, mod.lam_per_year, base.lam_per_year)
    delta = np.where(on, mod.delta_per_year, base.delta_per_year)
    mu2 = np.where(on, mod.mu2_per_year, base.mu2_per_year)

    # Initiated-cell supply, taken as constant in age. Nunney's fit selects four
    # rate-limiting stages from a *cross-breed lifetime* relation, not from an age-incidence
    # curve, and a two-stage process with clonal expansion already generates an apparent
    # multistage age exponent on its own - the hazard rises as a power of age while clones
    # are accumulating and only becomes exponential later. Adding power-law pre-initiation
    # stages on top of that would count the same age dependence twice. The apparent exponent
    # the model produces over the early years is therefore left free, and checked against
    # Nunney's four stages afterwards rather than imposed.
    nu = np.where(on, mod.nu_per_year, base.nu_per_year) * np.ones_like(ages)

    # P[s, k] = probability an initiated cell born at step s leaves no malignancy by step k.
    p = _clone_survival_backward(lam, delta, mu2, dt)
    log_surv = np.zeros(n + 1, dtype=np.float64)
    for k in range(1, n + 1):
        integrand = nu[: k + 1] * (1.0 - p[: k + 1, k])
        log_surv[k] = -_trapz(integrand, dx=dt)
        if clones_at_birth:
            log_surv[k] -= clones_at_birth * (1.0 - p[0, k])

    hazard = np.zeros(n + 1, dtype=np.float64)
    hazard[1:] = -np.diff(log_surv) / dt
    hazard[0] = hazard[1]
    return ages, np.clip(hazard, 0.0, None)


def _noncancer_hazard(
    ages: npt.NDArray[np.float64],
    level: float,
    *,
    slope: float = NONCANCER_GOMPERTZ_SLOPE,
) -> npt.NDArray[np.float64]:
    """Gompertz hazard for every cause other than cancer, flat before senescence onset."""
    out = np.full_like(ages, level)
    senescent = ages > SENESCENCE_ONSET_YEARS
    out[senescent] = level * np.exp(slope * (ages[senescent] - SENESCENCE_ONSET_YEARS))
    return out


def _outcome_shares(
    ages: npt.NDArray[np.float64],
    cancer: npt.NDArray[np.float64],
    other: npt.NDArray[np.float64],
) -> tuple[float, float, float, float]:
    """Cancer-death and other-death probability, and median and mean survival.

    The median and the mean answer different questions and diverge sharply for anything
    acting late in life. Removing deaths that fall after the median cannot move the 50th
    percentile, but it does move life expectancy, so a late intervention shows almost
    nothing on the median and a real gain on the mean.
    """
    total = cancer + other
    dt = float(ages[1] - ages[0])
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (total[1:] + total[:-1]) * dt)])
    surv = np.exp(-cum)
    p_cancer = _trapz(cancer * surv, dx=dt)
    p_other = _trapz(other * surv, dx=dt)
    if surv[-1] > 0.5:
        median = float(ages[-1])
    else:
        median = float(np.interp(-0.5, -surv, ages))
    mean = _trapz(surv, dx=dt)
    return p_cancer, p_other, median, mean


@lru_cache(maxsize=256)
def _fit_net_growth(
    lam: float,
    horizon: float,
    target_slope: float,
    steps_per_year: int,
) -> float:
    """Solve for the net clone-expansion rate that reproduces the observed hazard slope.

    The hazard is linear in the initiated-cell supply and independent of the competing
    hazard, so its *slope* can be fitted on its own, before anything else. The target is the
    Agria log-linear tumour-mortality slope of 0.4006 per year of age between ages 5 and 10,
    which corresponds to a doubling time of 1.73 years.

    The net expansion rate comes out below the target slope, because the unresolved
    pre-initiation stages contribute their own power-law rise in age on top of the
    exponential clone expansion. That split is the substantive content of fitting here rather
    than asserting it: a pure Armitage-Doll chain and a pure clonal-expansion process both
    fit canine data over the narrow 5-to-10-year window where dogs actually die of cancer,
    and they diverge outside it. This model contains both terms and lets the fit apportion
    them.
    """

    def realised(net: float) -> float:
        params = CarcinogenesisParams(nu_per_year=1e-6, lam_per_year=lam, net_growth_per_year=net)
        ages, hazard = hazard_curve(params, horizon_years=horizon, steps_per_year=steps_per_year)
        sel = (ages >= 5.0) & (ages <= 10.0)
        y = np.log(np.clip(hazard[sel], 1e-300, None))
        return float(np.polyfit(ages[sel], y, 1)[0])

    lo, hi = -0.5, min(target_slope + 0.5, 0.95 * lam)
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if realised(mid) < target_slope:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@lru_cache(maxsize=512)
def _baseline_cached(
    weight_kg: float,
    breed_mrr: float,
    lam: float,
    net_growth: float,
    horizon: float,
    steps_per_year: int,
    noncancer_slope_value: float,
) -> tuple[float, float]:
    """Solve for the initiated-cell supply and non-cancer hazard level for one dog.

    Two unknowns, two published constraints: median all-cause survival must equal the
    size-expected lifespan, and the cancer share of deaths must equal Nunney's fit. Solved by
    alternating bisection, which converges in a handful of rounds because the two constraints
    are close to orthogonal - the supply moves the cancer share, the non-cancer level moves
    the median.
    """
    target_lifespan = max(4.0, 13.3 - 0.08 * weight_kg)
    target_share = float(
        np.clip(NUNNEY_A4 * weight_kg * target_lifespan**4 * breed_mrr, 1e-4, 0.90)
    )

    nu = 1e-7 * weight_kg
    level = 0.01

    for _ in range(90):
        params = CarcinogenesisParams(
            nu_per_year=nu, lam_per_year=lam, net_growth_per_year=net_growth
        )
        ages, cancer = hazard_curve(params, horizon_years=horizon, steps_per_year=steps_per_year)
        other = _noncancer_hazard(ages, level, slope=noncancer_slope_value)
        p_cancer, p_other, median, _mean = _outcome_shares(ages, cancer, other)

        # Match the median lifespan by moving the competing hazard.
        if median > target_lifespan:
            level *= 1.0 + 0.5 * min(2.0, (median - target_lifespan) / target_lifespan * 4)
        else:
            level /= 1.0 + 0.5 * min(2.0, (target_lifespan - median) / target_lifespan * 4)
        level = float(np.clip(level, 1e-6, 5.0))

        # Match the cancer share by moving the initiated-cell supply.
        share = p_cancer / max(p_cancer + p_other, 1e-12)
        ratio = target_share / max(share, 1e-9)
        nu *= float(np.clip(ratio**0.75, 0.2, 5.0))
        # The ceiling is deliberately far above anything the fit needs. An initiated cell's
        # chance of ever throwing a malignancy is small - malignant conversion runs at about
        # 1e-6 per cell-year - so the supply that reproduces an observed cancer share is
        # large in absolute terms, and a 60 kg dog has on the order of 1e13 cells to draw it
        # from. An earlier ceiling of 1e3 silently bound in giant breeds and was mistaken for
        # a conflict between data sources.
        nu = float(np.clip(nu, 1e-14, 1e12))

    return nu, level


def baseline_params(
    dog: DogProfile,
    *,
    lam_per_year: float = 3.0,
    net_growth_per_year: float = AGRIA_CANCER_LOG_SLOPE,
    steps_per_year: int = 12,
) -> tuple[CarcinogenesisParams, float]:
    """Return the fitted baseline parameters and non-cancer hazard level for a dog."""
    target_slope = net_growth_per_year
    if dog.sex == "female":
        target_slope = target_slope + AGRIA_CANCER_SEX_SLOPE_FEMALE
    net = _fit_net_growth(
        round(lam_per_year, 4),
        round(dog.horizon, 2),
        round(target_slope, 5),
        steps_per_year,
    )
    nu, level = _baseline_cached(
        round(dog.weight_kg, 3),
        round(dog.breed_cancer_mrr, 4),
        round(lam_per_year, 4),
        round(net, 5),
        round(dog.horizon, 2),
        steps_per_year,
        round(noncancer_slope(dog.weight_kg), 5),
    )
    return (
        CarcinogenesisParams(nu_per_year=nu, lam_per_year=lam_per_year, net_growth_per_year=net),
        level,
    )


# --------------------------------------------------------------------------------------
# Exposure
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExposureProfile:
    """Time-averaged target engagement produced by one dosing schedule.

    Parameters
    ----------
    mtorc1_engagement:
        Mean fraction of mTORC1 inhibited over the dosing cycle. In dogs this saturates
        early: Paoloni et al. (2010) found phospho-S6 ribosomal protein in dog PBMC fully
        modulated at the *lowest* dose tested and no relationship between the degree of
        inhibition and Cmax, trough or AUC, so the engagement curve is steep and its EC50 is
        low relative to any dose anyone would give.
    lymphocyte_suppression:
        Mean suppression of mitogen-driven lymphocyte proliferation, averaged over a
        multi-day clonal-expansion window rather than over an instant. This is the quantity
        that separates weekly from daily dosing, because a T-cell response takes days and a
        weekly schedule leaves most of them drug-free.
    peak_ng_ml, trough_ng_ml:
        Whole-blood concentrations at the ends of the cycle, for reporting.

    """

    mtorc1_engagement: float
    lymphocyte_suppression: float
    peak_ng_ml: float
    trough_ng_ml: float


def weekly_exposure_profile(
    *,
    cmax_ng_ml: float,
    half_life_h: float,
    interval_h: float = 168.0,
    mtorc1_ec50_ng_ml: float = 0.3,
    lymphocyte_ic50_ng_ml: float = 0.91,
    expansion_window_h: float = 120.0,
    hill: float = 1.5,
    exposure_multiplier: float = 1.0,
    accumulate: bool = True,
) -> ExposureProfile:
    """Engagement of mTORC1 and of lymphocyte proliferation under an intermittent schedule.

    The concentration is taken as a mono-exponential decay from ``cmax_ng_ml`` across the
    interval, which is adequate because absorption is fast relative to a weekly cycle
    (dog Tmax about 2 h against a 168 h interval).

    ``lymphocyte_ic50_ng_ml`` defaults to 0.91 ng/mL, the 1.0 nM whole-blood IC50 for
    mitogen-driven lymphocyte proliferation measured **in rat** whole blood by Ferron and
    Jusko (1999). That is a species mismatch and is flagged as such; it is used because no
    canine value exists and because whole blood is the right matrix, which matters more here
    than the species does - a plasma or free-concentration IC50 compared against a
    whole-blood dog concentration would be wrong by two orders of magnitude, sirolimus being
    about 95% sequestered in erythrocytes.

    The lymphocyte term is averaged over ``expansion_window_h`` - the duration of a T-cell
    clonal expansion - and then over all possible start times within the cycle, because what
    suppresses an immune response is sustained inhibition across its expansion, not a brief
    peak.
    """
    ke = math.log(2.0) / half_life_h
    cmax = max(cmax_ng_ml * exposure_multiplier, 1e-9)
    if accumulate:
        # Steady-state peak after repeated dosing. At a weekly interval against a 16-39 h
        # half-life this factor is essentially 1, which is the arithmetic behind the claim
        # that weekly dosing does not accumulate; at a daily interval it is 2 to 3, which is
        # why the same mg/kg given daily is a different drug.
        cmax = cmax / (1.0 - math.exp(-ke * interval_h))
    grid = np.linspace(0.0, interval_h, 1024)
    conc = cmax * np.exp(-ke * grid)

    def occupancy(ic50: float) -> npt.NDArray[np.float64]:
        x: npt.NDArray[np.float64] = (conc / ic50) ** hill
        return np.asarray(x / (1.0 + x), dtype=np.float64)

    mtorc1 = _trapz(occupancy(mtorc1_ec50_ng_ml), dx=float(grid[1] - grid[0])) / interval_h

    lympho_inst = occupancy(lymphocyte_ic50_ng_ml)
    # Circular moving average over the expansion window: a T-cell response can begin at any
    # phase of the dosing cycle, and the window may be longer than one cycle, so the
    # steady-state profile is tiled over as many cycles as the window spans before averaging.
    samples = len(grid) - 1
    window = max(1, round(expansion_window_h / interval_h * samples))
    cycles = math.ceil(window / samples) + 1
    tiled = np.tile(lympho_inst[:-1], cycles)
    kernel = np.ones(window) / window
    rolled = np.convolve(tiled, kernel, mode="valid")
    lympho = float(np.mean(rolled[:samples])) if len(rolled) >= samples else float(np.mean(rolled))

    return ExposureProfile(
        mtorc1_engagement=float(np.clip(mtorc1, 0.0, 1.0)),
        lymphocyte_suppression=float(np.clip(lympho, 0.0, 1.0)),
        peak_ng_ml=float(cmax),
        trough_ng_ml=float(cmax * math.exp(-ke * interval_h)),
    )


def immune_clearance_effect(
    exposure: ExposureProfile,
    *,
    immune_weight: float = 0.30,
    rejuvenation_gain: float = 0.35,
    suppression_loss: float = 0.60,
) -> float:
    """Fractional change in clone clearance from the drug's effect on immunity.

    Two opposing terms, which is the whole point:

    * **Loss.** Sustained suppression of lymphocyte proliferation removes immune clearance,
      scaled by how much of clearance is immune-mediated. This is the mechanism behind the
      label's lymphoma warning, and it was observed under continuous combined
      immunosuppression at troughs of 12-24 ng/mL, not under intermittent dosing.
    * **Gain.** Intermittent mTORC1 inhibition with a long drug-free interval *improves*
      immune function. In elderly humans, low-dose everolimus cut PD-1-positive CD4 and CD8
      T cells by 30% and 37% and raised influenza antibody titres about 20%, and the
      follow-up trial cut infections by 38% over the next year. Critically, the response was
      an inverted U: the two lower regimens met the endpoint and the highest did not. In
      mice, an every-five-days schedule spared glucose tolerance and the immune compartment
      that daily dosing damaged.

    The gain term is therefore gated on there being a recovery window - it is multiplied by
    ``(1 - suppression) ** 2`` - and the loss term grows with sustained suppression. Both
    coefficients are anchored to the *magnitude* of those immune readouts, not to any
    measurement of tumour clearance, and no experiment has measured either against a tumour
    challenge at low intermittent exposure. They are the model's weakest numbers and are
    swept.
    """
    s = exposure.lymphocyte_suppression
    gain = rejuvenation_gain * exposure.mtorc1_engagement * (1.0 - s) ** 2
    loss = suppression_loss * s
    return immune_weight * (gain - loss)


# --------------------------------------------------------------------------------------
# Agent effects
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentOncoEffect:
    """An agent's fractional effects on the four carcinogenesis channels."""

    agent_id: str
    initiation: float = 0.0
    promotion: float = 0.0
    clearance: float = 0.0
    conversion: float = 0.0
    basis: str = "derived"
    notes: tuple[str, ...] = ()

    def as_mapping(self) -> dict[str, float]:
        """Channel effects as a plain mapping."""
        return {
            "initiation": self.initiation,
            "promotion": self.promotion,
            "clearance": self.clearance,
            "conversion": self.conversion,
        }

    def scaled(self, factor: float) -> AgentOncoEffect:
        """Return the effect with every channel scaled, e.g. by target engagement."""
        return replace(
            self,
            initiation=self.initiation * factor,
            promotion=self.promotion * factor,
            clearance=self.clearance * factor,
            conversion=self.conversion * factor,
        )


def node_channel_weights() -> dict[str, dict[str, float]]:
    """Map mechanism-graph nodes onto carcinogenesis channels.

    The coefficient is the fractional effect on that channel per unit increase in the node.
    Signs follow the biology, not the marketing: raising ``AUTOPHAGY`` raises clearance,
    raising ``MTORC1`` raises promotion, raising ``OXIDATIVE_DAMAGE`` raises initiation, and
    raising ``SENESCENT_BURDEN`` lowers clearance while raising promotion through the
    senescence-associated secretory phenotype.

    One sign here is counter-intuitive and deliberate: suppressing oxidative damage lowers
    *initiation* but, in an animal that already carries initiated clones, also removes part
    of the oxidative pressure that culls them, so strong antioxidant effects carry a small
    negative clearance term. That is the mechanism behind N-acetylcysteine and vitamin E
    accelerating the progression of established tumours in mouse models while doing nothing
    to tumour initiation, and behind the vitamin E arm of SELECT raising prostate cancer
    incidence in men. Any model that treats antioxidant capacity as monotonically
    cancer-protective gets those results backwards.
    """
    return {
        "OXIDATIVE_DAMAGE": {"initiation": 0.08, "conversion": 0.04, "clearance": 0.03},
        "ROS_MITO": {"initiation": 0.05, "conversion": 0.03, "clearance": 0.03},
        "LIVER_OXIDATIVE_STRESS": {"initiation": 0.04, "conversion": 0.02},
        "GSH_POOL": {"initiation": -0.04, "clearance": -0.03},
        "NRF2": {"initiation": -0.04, "clearance": -0.03, "promotion": 0.01},
        "SOD": {"initiation": -0.02, "clearance": -0.02},
        "CATALASE": {"initiation": -0.02, "clearance": -0.02},
        "CYSTEINE_POOL": {"initiation": -0.02, "clearance": -0.02},
        "TELOMERE": {"initiation": -0.03, "conversion": -0.02},
        "MTORC1": {"promotion": 0.035, "clearance": -0.015},
        "IGF1": {"promotion": 0.030, "clearance": -0.010},
        "INSULIN_SIGNALING": {"promotion": 0.022},
        "ADIPOSITY": {"promotion": 0.020, "initiation": 0.01},
        "NFKB": {"promotion": 0.018, "clearance": -0.010},
        "IL6": {"promotion": 0.012},
        "TNF": {"promotion": 0.012},
        "IL1B": {"promotion": 0.010},
        "SASP": {"promotion": 0.018, "clearance": -0.008},
        "PTGS2_COX2": {"promotion": 0.014},
        "ALOX5_LOX": {"promotion": 0.008},
        "MUSCLE_PROTEIN_SYNTHESIS": {"promotion": 0.004},
        "AUTOPHAGY": {"clearance": 0.030, "promotion": -0.010},
        "MITOPHAGY": {"clearance": 0.014},
        "SENESCENT_BURDEN": {"clearance": -0.016, "promotion": 0.012},
        "CDKN2A_P16": {"clearance": -0.006, "promotion": 0.004},
        "BCL2_BCLXL": {"clearance": -0.020},
        "FOXO3": {"clearance": 0.018, "promotion": -0.008},
        "SIRT1": {"clearance": 0.008, "promotion": -0.004},
        "SIRT3": {"clearance": 0.004},
        "AMPK": {"promotion": -0.016, "clearance": 0.010},
        "TREG_ORAL_TOLERANCE": {"clearance": -0.012},
        "IGA_MUCOSAL": {"clearance": 0.004},
        "LPS_TRANSLOCATION": {"promotion": 0.010},
        "SCFA_BUTYRATE": {"promotion": -0.008, "clearance": 0.006},
        "TIGHT_JUNCTION": {"promotion": -0.006},
        "MEMBRANE_PUFA": {"promotion": -0.004},
        "RESOLVINS": {"promotion": -0.008},
        "NAD_POOL": {"clearance": 0.006, "promotion": 0.006},
    }


def channel_effects_from_targets(
    targets: Iterable[Mapping[str, Any]],
    *,
    weights: Mapping[str, Mapping[str, float]] | None = None,
    cap: float = 0.12,
) -> dict[str, float]:
    """Derive channel effects from an agent's mechanism-graph targets.

    Each target contributes ``sign * confidence * coefficient``. The sum is squashed with
    ``tanh`` so that an agent annotated against many nodes cannot accumulate an unbounded
    effect - the breadth of an annotation is a property of how well the agent has been
    written up, not of how strongly it acts, and the regimen layer of this project has
    already been caught rewarding annotation breadth.
    """
    table = dict(weights or node_channel_weights())
    raw: dict[str, float] = dict.fromkeys(CHANNELS, 0.0)
    for target in targets:
        node = str(target.get("node", ""))
        if node not in table:
            continue
        sign = float(target.get("sign", 0) or 0)
        conf = float(target.get("confidence", 0.5) or 0.5)
        for channel, coeff in table[node].items():
            raw[channel] += sign * conf * coeff
    return {ch: float(cap * math.tanh(raw[ch] / cap)) for ch in CHANNELS}


# ---------------------------------------------------------------------------
# Dose response
# ---------------------------------------------------------------------------
#
# The curated channel coefficients above are the effect measured in one anchoring
# experiment, at that experiment's dose. Applying them flat to whatever dose a dog
# actually receives is the same mistake the harm model made before it was given a margin
# of exposure, and it is wrong in both directions: it over-charges a trace dose in a blend
# and under-charges a dose above the one that was studied.
#
# The shape is NOT proportional. Three independent lines say it saturates:
#
#   * Kashif 2023 (Redox Biol, doi 10.1016/j.redox.2023.102619) gave four antioxidants at
#     two doses a factor of ten apart and measured the same 1.6-2.0x rise in lymph-node
#     metastasis at both, concluding there is "a threshold dose in vivo which is easily
#     reached by dietary supplementation after which there is no further increase".
#   * Huang 2020 (Cancer Epidemiol Biomarkers Prev, doi 10.1158/1055-9965.EPI-20-0187)
#     measured serum alpha-tocopherol in two trials of the same chemical form: 50 IU/day
#     raised it 60% and 400 IU/day raised it 139%. An eight-fold dose bought 2.3 times the
#     fractional rise. Those two points fit a one-site saturating curve exactly and fix its
#     half-saturating dose at 0.48 mg alpha-tocopherol equivalents per kg per day.
#   * Le Gal 2021 (Antioxidants, doi 10.3390/antiox10020163) ran MitoQ and MitoTEMPO
#     through the same melanoma and lung models and got no change in tumours AND no change
#     in 8-hydroxyguanosine or gamma-H2AX. Antioxidants that did not move the DNA-oxidation
#     biomarker did not promote tumours, which is the evidence that the right scaling
#     variable is the biomarker and not the milligram.
#
# So the effect is scaled by how far up the saturating curve the dog's dose sits relative
# to the anchoring study's dose. The consequence is uncomfortable and is the point: because
# half-saturation sits at or below ordinary supplement doses, cutting the dose buys very
# little. A supplement at a fifth of the studied dose still carries most of the effect.
# Dose-scaling is not a way out of the antioxidant result; it is a way of showing that it
# cannot be dosed around.

VITAMIN_E_IU_TO_ALPHA_TE_MG = 0.45
"""mg alpha-tocopherol equivalents per IU of all-rac-alpha-tocopheryl acetate.

The synthetic ester is a racemic mixture and only the 2R stereoisomers are retained, so an
IU of it is worth about 0.45 mg of activity. Natural RRR material is about 1.49 times richer
per IU. Every vitamin E figure in this module is in alpha-TE mg, never in IU, because the
two differ by a factor of 2.2 depending on the form and that has been mis-stated before.
"""


@dataclass(frozen=True)
class DoseResponse:
    """A saturating dose-response for one agent's cancer-channel effect.

    ``half_saturating`` and ``anchor_dose`` are both in mg per kg body weight per day of the
    same stated substance, and ``substance`` names it, because a dose of a blend is not a
    dose of its active constituent and a dose in IU is not a dose in mg.
    """

    half_saturating_mg_per_kg_day: float
    anchor_dose_mg_per_kg_day: float
    substance: str
    basis: str
    hill: float = 1.0

    def __post_init__(self) -> None:
        if self.half_saturating_mg_per_kg_day <= 0.0:
            raise ValueError("half_saturating_mg_per_kg_day must be positive")
        if self.anchor_dose_mg_per_kg_day <= 0.0:
            raise ValueError("anchor_dose_mg_per_kg_day must be positive")
        if self.hill <= 0.0:
            raise ValueError("hill must be positive")

    def saturation(self, dose_mg_per_kg_day: float) -> float:
        """Fraction of the maximum attainable effect reached at this dose."""
        if dose_mg_per_kg_day <= 0.0:
            return 0.0
        d = dose_mg_per_kg_day**self.hill
        k = self.half_saturating_mg_per_kg_day**self.hill
        return float(d / (d + k))

    def scale(self, dose_mg_per_kg_day: float) -> float:
        """Multiplier on the curated coefficients for a dog receiving this dose.

        1.0 means the dog is at the anchoring study's dose. The ratio is bounded above by
        ``1 / saturation(anchor)``, so a dose far above the studied one cannot inflate the
        effect without limit - which is what the ten-fold null in Kashif 2023 requires.
        """
        anchor = self.saturation(self.anchor_dose_mg_per_kg_day)
        if anchor <= 0.0:
            return 0.0
        return float(self.saturation(dose_mg_per_kg_day) / anchor)


def fit_half_saturating(
    dose_low: float, fraction_low: float, dose_high: float, fraction_high: float
) -> tuple[float, float]:
    """Fit a one-site saturating curve through two measured dose-biomarker points.

    Returns ``(half_saturating_dose, maximum_fractional_change)`` in the units the doses were
    given in. This is what turns the two serum alpha-tocopherol measurements into a dose
    axis; with only two points the fit is exact rather than over-determined, so it carries no
    residual and should not be read as confirming the one-site shape - only as being
    consistent with it.
    """
    if dose_low <= 0.0 or dose_high <= 0.0:
        raise ValueError("doses must be positive")
    if dose_low >= dose_high:
        raise ValueError("dose_low must be below dose_high")
    if fraction_low <= 0.0 or fraction_high <= fraction_low:
        raise ValueError("the higher dose must give the larger fractional change")
    ratio = fraction_high / fraction_low
    denom = ratio * dose_low - dose_high
    if denom >= 0.0:
        raise ValueError(
            "these two points are proportional or super-linear, so no saturating curve fits"
        )
    half = dose_low * dose_high * (1.0 - ratio) / denom
    maximum = fraction_low * (dose_low + half) / dose_low
    return float(half), float(maximum)


DOSE_RESPONSES: dict[str, DoseResponse] = {
    "031-vitamin-e": DoseResponse(
        half_saturating_mg_per_kg_day=0.4832,
        anchor_dose_mg_per_kg_day=2.0857,
        substance="alpha-tocopherol equivalents",
        basis=(
            "measured: fitted exactly through the two serum alpha-tocopherol points in "
            "Huang 2020 (50 IU/day -> +60%, 400 IU/day -> +139%, same all-rac ester), "
            "converted at 0.45 mg alpha-TE per IU and 86.3 kg body weight. The anchor is "
            "SELECT's own 400 IU/day, the dose that raised prostate cancer 17%."
        ),
    ),
    "022-n-acetylcysteine": DoseResponse(
        half_saturating_mg_per_kg_day=20.0,
        anchor_dose_mg_per_kg_day=160.0,
        substance="N-acetylcysteine",
        basis=(
            "inferred, not measured. The anchor is the 1 g/L drinking water in Sayin 2014 "
            "and Le Gal 2015, which the same laboratory states is 160 mg/kg/day at an "
            "assumed 160 mL/kg/day water intake. No second dose was tested, so the "
            "half-saturating value is taken from the shape rather than from NAC data: "
            "Kashif 2023 found the effect already flat at a tenth of its high dose, and "
            "glutathione synthesis saturates in cysteine at the ligase step, so the curve "
            "must turn over well below the anchor. Swept in the uncertainty run."
        ),
    ),
    "073-glynac": DoseResponse(
        half_saturating_mg_per_kg_day=20.0,
        anchor_dose_mg_per_kg_day=160.0,
        substance="N-acetylcysteine moiety",
        basis="as N-acetylcysteine; the glycine arm carries no tumour-promotion anchor.",
    ),
}
"""Per-agent dose responses, keyed by catalogue id.

Only the agents whose anchoring experiment has a usable dose appear here. An agent with no
entry keeps its flat coefficient and is reported as unscaled, which is honest about the gap
rather than inventing a dose axis. Quercetin, resveratrol, sulforaphane and melatonin are
deliberately absent: their dose reversals are measured only in cell culture, in micromolar,
and the review that collected them (Jodynis-Liebert 2020, doi 10.3390/jcm9030718) found just
two rodent experiments showing a reversal for any phytochemical, neither of them oncologic.
The NRF2 tumour-acceleration experiments cannot be placed on a dose axis at all, because the
exposure in them is a Keap1 or Nfe2l2 genotype rather than a dose of anything.
"""

OMEGA3_PEROXIDATION_REVERSAL_MG_PER_KG_DAY = 20.0
"""Dose of DHA above which measured peroxidation rises rather than falls.

Guillot 2009 (FASEB J, doi 10.1096/fj.09-133421) stepped twelve men through 200, 400, 800
and 1600 mg DHA a day for two weeks each and measured urinary isoprostanes at every step:
significantly LOWER at 200 mg/day and HIGHER at 1600. At an assumed 80 kg that is 2.5 and 20
mg/kg/day. Veicel 2015 confirms the low side (400 mg/day, F2-isoprostanes -19.6%).

This matters because the routine canine fish-oil dose is 50-110 mg EPA+DHA/kg/day, which is
two to five times the dose at which the human measurement turned over. A dog on fish oil is
on the pro-oxidant side of its own dose-response, not the antioxidant side.
"""


def omega3_channels(dose_mg_per_kg_day: float) -> dict[str, float]:
    """Cancer channels for long-chain omega-3 at a stated EPA+DHA dose.

    Omega-3 is handled apart from the antioxidants because it is not an antioxidant. EPA and
    DHA have no phenol, thiol or enediol group and donate no electron; their bis-allylic
    hydrogens make them substrates of chain peroxidation rather than terminators of it, and
    DHA's six double bonds make it the most peroxidisable fatty acid in an ordinary diet. So
    it must not carry the negative clearance term that the scavengers carry - there is no
    scavenging to charge for.

    What it carries instead is the mirror image. Above the measured reversal dose the
    supplement raises lipid peroxidation, and by the same mechanism that makes antioxidants
    harmful in this model - oxidative pressure culls initiated clones - raising it is mildly
    protective. The term is therefore positive on clearance above the reversal and slightly
    negative below it.

    The size is held small on purpose. VITAL randomised 25,871 people to 840 mg EPA+DHA a day
    and found invasive cancer HR 1.03 (0.93-1.13), a clean null, so whatever this mechanism
    is worth in a human at 10 mg/kg/day is inside that interval. The only positive signal,
    Brasky 2013's prostate HR 1.43, is observational, has no dose at all, and spans a 1.6
    percentage-point range of plasma phospholipid composition that ordinary diet covers.
    """
    if dose_mg_per_kg_day < 0.0:
        raise ValueError("dose must not be negative")
    reversal = OMEGA3_PEROXIDATION_REVERSAL_MG_PER_KG_DAY
    # Signed, saturating in log dose about the measured reversal point.
    if dose_mg_per_kg_day <= 0.0:
        peroxidation = 0.0
    else:
        peroxidation = math.tanh(math.log(dose_mg_per_kg_day / reversal) / math.log(8.0))
    return {
        "initiation": 0.0,
        # Resolvin and protectin signalling, dose-independent at supplement doses.
        "promotion": -0.012,
        # Positive above the reversal dose, slightly negative below it.
        "clearance": 0.012 * peroxidation,
        "conversion": 0.0,
    }


# ---------------------------------------------------------------------------
# Multi-ingredient products
# ---------------------------------------------------------------------------

CYSTEINE_MW = 121.16
NAC_MW = 163.2
METHIONINE_MW = 149.21
GLUTATHIONE_MW = 307.3

METHIONINE_TRANSSULFURATION_FRACTION = 0.30
"""Share of a methionine dose that reaches cysteine rather than protein or methylation.

Transsulfuration is regulated and competes with remethylation and protein synthesis, so a
milligram of methionine is not a milligram of cysteine. 0.30 is a working figure, not a
measured dog flux, and the product scores are reported with it swept.
"""

ORAL_GLUTATHIONE_BIOAVAILABILITY = 0.30
"""Fraction of swallowed glutathione that reaches the systemic pool as cysteine equivalents.

Intact glutathione is largely hydrolysed by gut gamma-glutamyl transpeptidase, so an oral
dose acts mostly as its constituent amino acids. Held low and flagged.
"""


def cysteine_equivalents_mg(
    *,
    n_acetylcysteine_mg: float = 0.0,
    methionine_mg: float = 0.0,
    glutathione_mg: float = 0.0,
) -> float:
    """Put every glutathione precursor in a product on one basis: mg of cysteine delivered.

    A product that stacks N-acetylcysteine, methionine and glutathione is not three separate
    small doses, because all three feed the same pool through the same rate-limiting ligase.
    Adding them as labelled milligrams would be wrong in both directions - the molecular
    weights differ by a factor of two and the three routes differ in yield by a factor of
    three. Scoring them separately against separate thresholds would miss the stacking
    entirely, which is the thing worth knowing about a liver formula.
    """
    for value in (n_acetylcysteine_mg, methionine_mg, glutathione_mg):
        if value < 0.0:
            raise ValueError("ingredient masses must not be negative")
    from_nac = n_acetylcysteine_mg * CYSTEINE_MW / NAC_MW
    from_met = methionine_mg * CYSTEINE_MW / METHIONINE_MW * METHIONINE_TRANSSULFURATION_FRACTION
    from_gsh = glutathione_mg * CYSTEINE_MW / GLUTATHIONE_MW * ORAL_GLUTATHIONE_BIOAVAILABILITY
    return float(from_nac + from_met + from_gsh)


def nac_equivalent_mg(cysteine_mg: float) -> float:
    """Express a cysteine load back as the mass of N-acetylcysteine that would deliver it.

    The anchoring tumour-promotion experiment was dosed in N-acetylcysteine, so the dose axis
    has to be in those units for the dose response to apply.
    """
    if cysteine_mg < 0.0:
        raise ValueError("cysteine_mg must not be negative")
    return float(cysteine_mg * NAC_MW / CYSTEINE_MW)


DOG_ASCORBATE_SYNTHESIS_MG_PER_KG_DAY = 40.0
"""Ascorbate a dog makes for itself each day, per kg of body weight.

Dogs are not primates and are not guinea pigs: they carry a working L-gulonolactone oxidase
and synthesise ascorbate in the liver. Published estimates of the rate span roughly 18 to 40
mg/kg/day. The high end is used here because it makes a supplement look smaller, so the
number is the conservative one for anyone hoping the supplement matters.

The consequence is the one that matters for a joint formula: a supplemental dose has to be
read as a fractional addition to a pool that is already full, exactly as the harm model reads
an oxalate dose against the dog's habitual oxalate load. 100 mg in a dog of 11.3 kg is 8.8
mg/kg/day, which is a fifth of what the dog already makes - and unlike a human, the dog has
no deficit for it to correct.
"""


def ascorbate_fractional_load(dose_mg_per_kg_day: float) -> float:
    """Fractional rise in a dog's ascorbate supply from a supplemental dose."""
    if dose_mg_per_kg_day < 0.0:
        raise ValueError("dose must not be negative")
    return float(dose_mg_per_kg_day / DOG_ASCORBATE_SYNTHESIS_MG_PER_KG_DAY)


@dataclass(frozen=True)
class ProductIngredient:
    """One labelled ingredient of a multi-ingredient product."""

    name: str
    mg_per_unit: float
    agent_id: str | None = None
    note: str = ""


@dataclass(frozen=True)
class Product:
    """A multi-ingredient product dosed by body weight."""

    name: str
    ingredients: tuple[ProductIngredient, ...]
    kg_per_unit: float
    source: str

    def dose_mg_per_kg_day(self, name: str) -> float:
        """Dose of one named ingredient, per kg of dog per day."""
        for item in self.ingredients:
            if item.name == name:
                return float(item.mg_per_unit / self.kg_per_unit)
        raise KeyError(name)


DOG_SELENIUM_REQUIREMENT_MCG_PER_KG_DAY = 3.5
"""A dog's daily selenium requirement, per kg of body weight (NRC recommended allowance).

Selenium is a nutrient before it is anything else, and an ordinary complete food already
meets this. A supplement's cancer-relevant dose is therefore only its EXCESS over what the
dog already gets, in the same way the harm model charges only a supplement's excess over the
dog's habitual oxalate load. Scoring the labelled microgram count against a trial dose that
was itself pure excess over a replete diet double-counts the diet.
"""

SELECT_SELENIUM_EXCESS_MCG_PER_KG_DAY = 2.3
"""The selenium excess per kg in SELECT: 200 mcg/day of selenomethionine over 86.3 kg.

Worth stating plainly because it is a weak anchor: SELECT's selenium arm found prostate
cancer HR 1.09 with a confidence interval spanning no effect, so this dose axis is pinned to
a null. The selenium coefficient should be read as an upper bound rather than a measurement,
and the model reports selenium's contribution separately for that reason.
"""


def selenium_scale(
    supplement_mcg_per_kg_day: float, *, diet_meets_requirement: bool = True
) -> float:
    """Multiplier on the selenium coefficients for a supplemental dose.

    With a complete diet the requirement is already met, so the whole supplemental dose is
    excess and is compared against SELECT's excess. The result is usually small, and for a
    dose at or below the requirement it is smaller still.
    """
    if supplement_mcg_per_kg_day < 0.0:
        raise ValueError("dose must not be negative")
    excess = supplement_mcg_per_kg_day
    if not diet_meets_requirement:
        excess = max(0.0, supplement_mcg_per_kg_day - DOG_SELENIUM_REQUIREMENT_MCG_PER_KG_DAY)
    return float(excess / SELECT_SELENIUM_EXCESS_MCG_PER_KG_DAY)


BIOMARKER_HALF_LIFE_H: dict[str, float] = {
    "031-vitamin-e": 57.0,
    "022-n-acetylcysteine": 8.0,
    "073-glynac": 8.0,
    "059-quercetin": 18.0,
    "057-curcumin-alone": 2.0,
    "030-selenium": 1000.0,
}
"""How long the cancer-relevant biomarker stays up after a dose, as a half-life in hours.

This is the variable that decides whether dosing a supplement intermittently helps, and it
is a property of the biomarker rather than of the capsule:

  * alpha-tocopherol, 57 h - measured by deuterated RRR-alpha-tocopherol tracer in humans.
    Long, because it rides on lipoproteins and exchanges with tissue stores.
  * the glutathione rise after N-acetylcysteine, about 8 h - plasma NAC itself clears with a
    2-6 h half-life and the glutathione pool turns over in hours, so the rise is a pulse.
  * quercetin conjugates, about 18 h.
  * curcumin, about 2 h, and systemically almost absent at any oral dose.
  * selenium, of order weeks, because it is incorporated into selenoproteins. Intermittent
    dosing does essentially nothing to a selenium exposure.

The spread matters more than any single value. Two ingredients in the same product can
respond to an every-few-days schedule in completely different ways, and a product is not one
exposure just because it is one chew.
"""


def schedule_scale(
    agent_id: str,
    *,
    interval_h: float,
    dose_response: DoseResponse | None = None,
    dose_mg_per_kg_day: float | None = None,
    samples: int = 336,
) -> float:
    """Effect of an intermittent schedule relative to the same per-dose amount given daily.

    The level is accumulated to steady state and the SATURATION is averaged over the cycle,
    not the level. Averaging the level would be wrong in the direction that flatters
    intermittent dosing, because a saturating response turns a tall narrow peak into much
    less than its area.

    A long-lived biomarker barely notices the gaps, so spacing the doses out buys little. A
    short-lived one is down to nothing between doses, so spacing them out is close to
    proportional. That is the whole answer to whether giving a supplement twice a week helps,
    and it is different for different ingredients of the same product.
    """
    if interval_h <= 0.0:
        raise ValueError("interval_h must be positive")
    half_life = BIOMARKER_HALF_LIFE_H.get(agent_id)
    if half_life is None:
        return float(24.0 / interval_h)
    ke = math.log(2.0) / half_life

    def mean_saturation(interval: float) -> float:
        accumulation = 1.0 / (1.0 - math.exp(-ke * interval))
        times = np.linspace(0.0, interval, samples, endpoint=False, dtype=np.float64)
        level = accumulation * np.exp(-ke * times)
        if dose_response is None or dose_mg_per_kg_day is None:
            return float(level.mean())
        # Scale so that the peak of the daily schedule corresponds to the stated daily dose.
        peak_daily = 1.0 / (1.0 - math.exp(-ke * 24.0))
        equivalent = dose_mg_per_kg_day * level / peak_daily
        sat = np.array(
            [dose_response.saturation(float(value)) for value in equivalent],
            dtype=np.float64,
        )
        return float(sat.mean())

    daily = mean_saturation(24.0)
    if daily <= 0.0:
        return 0.0
    return float(mean_saturation(interval_h) / daily)


# ---------------------------------------------------------------------------
# Tumour type: lymphoid versus solid
# ---------------------------------------------------------------------------
#
# Everything above scores all tumours as one. That is the right default - the calibration
# data, Nunney's cancer-death share and the Agria hazard slope, are both all-tumour figures -
# but it cannot answer the question an owner actually asks about an immunosuppressant, which
# is whether it raises LYMPHOMA. Lymphoma deserves its own layer for four reasons, and they
# do not all point the same way:
#
#   1. Its age curve is a different shape. Fleming 2011 (J Vet Intern Med 25:187-98, 74,556
#      dogs) found that the risk of death rose with age for cardiovascular, endocrine and
#      urogenital causes "but not because of hematopoietic" ones. Median age at death from
#      lymphoma is 7.96 years against an all-cause median of 10.33 (Lewis 2018), so it kills
#      about two and a half years earlier than the average cause. A flatter, earlier hazard
#      means fewer rate-limiting stages and an earlier-established clone, which changes which
#      channel has leverage left by the time a dog is seven.
#
#   2. It is the lineage rapamycin acts on most directly. mTORC1 is the proliferation switch
#      of an activated lymphocyte, and a lymphoid tumour is a lymphocyte clone.
#
#   3. It is the lineage whose immune surveillance an immunosuppressant removes most
#      directly, and the one the human warning is built on.
#
#   4. The mTOR evidence in dogs is concentrated in one subtype. Boxer T-cell lymphomas carry
#      PTEN-mTOR pathway mutations (Elvers 2015), canine CD4+ peripheral T-cell lymphoma is
#      diffusely phospho-AKT positive in 6 of 6 nodes with mTOR gene-set enrichment (Owens
#      2024), while the B-cell side is TRAF3, NF-kB, POT1 and FBXW7 - not mTOR. Since B-cell
#      is two thirds of canine lymphoma, scoring the two together would average away the
#      mechanism.
#
# So both the benefit channel and the harm channel get larger for lymphoma than for the
# average tumour. Which one wins is the thing to compute rather than to assert, and it is the
# reason this layer exists.

CANINE_LYMPHOMA_SHARE_OF_CANCER_DEATHS = 0.16
"""Lymphoma's share of canine cancer deaths, from the Agria insured cohort.

Weakly held. It comes from combining two lymphosarcoma codes in the Swedish insurance data,
and a literature pass could not verify it against an independent source - Fleming 2011
reports deaths by organ system rather than by tumour type. Treat the lymphoma numbers as
proportionally uncertain to the same degree, and note that the direction of the rapamycin
answer below does not depend on it, only the size.
"""

CANINE_LYMPHOMA_MEDIAN_AGE_AT_DEATH_YEARS = 7.96
"""Median age at death from lymphoma (Lewis 2018, 95.5 months), against 10.33 all-cause."""

LYMPHOMA_SUBTYPES: dict[str, float] = {
    "b_cell": 0.657,
    "t_cell_high_grade": 0.274,
    "t_zone": 0.069,
}
"""Subtype shares of canine nodal lymphoma (Comazzi 2018, 1,446 immunophenotyped cases).

950 B-cell, 396 high-grade T-cell, 100 T-zone. Breed shifts this a long way: boxers run to
high-grade T-cell (OR 10.9) and Rottweilers almost entirely to B-cell (high-grade T-cell OR
0.12, so 95% of their lymphomas are B-cell).
"""

LYMPHOMA_SUBTYPE_MTOR_SENSITIVITY: dict[str, float] = {
    "b_cell": 0.5,
    "t_cell_high_grade": 2.0,
    "t_zone": 1.0,
}
"""How much more or less than an average tumour each subtype's promotion responds to mTORC1.

Set from which pathway drives each subtype, not fitted, because no canine lymphoma has ever
been treated with an mTOR inhibitor and no rapamycin IC50 against a canine lymphoma line
exists anywhere in the literature. The T-cell value is above one because that is where the
PTEN-mTOR mutations and the phospho-AKT staining are; the B-cell value is below one because
TRAF3 loss signals through non-canonical NF-kB, which rapamycin does not touch. These are the
softest numbers in this module and the lymphoma result is reported with them swept.
"""

PTLD_EBV_POSITIVE_FRACTION = 0.67
"""Fraction of adult post-transplant lymphoproliferative disease that is EBV-driven.

Luskin 2015 (Am J Transplant 15:2665-73): 67% of 176 adult solid-organ cases. Over 90% in
children (Fulchiero 2022), where recipients are commonly EBV-naive and the lesion is a
primary infection under suppression; and Kinch 2014's long-follow-up Swedish cohort puts the
EBV-negative share at 48%. 0.67 is the adult central value and 0.48-0.90 is the range.

This constant is the hinge of the whole lymphoma question. PTLD is what makes an owner afraid
that an immunosuppressant causes lymphoma, and in its classic form it is an EBV outbreak -
the virus rescues post-germinal-centre B cells whose immunoglobulin genotypes would otherwise
be incompatible with survival (Timms 2003). Canine lymphoma has no such driver: against 234
dogs and the largest tissue series tested, EBV qPCR was negative in 0 of 111, EBER in situ
hybridisation 0 of 10, and degenerate herpesvirus PCR 0 of 112, with the one earlier positive
report directly contradicted (Waugh 2015, J Gen Virol 96:1863-72). So only the EBV-negative
fraction of the PTLD mechanism transfers to a dog, and that fraction behaves like ordinary de
novo lymphoma under reduced surveillance - a real mechanism, but a slower and much weaker one
than the virus-driven lesion the warning was written about.
"""

LYMPHOID_IMMUNE_SURVEILLANCE_MULTIPLIER = 2.0
"""How much more of a lymphoid tumour's clearance is immune, relative to an average tumour.

Lymphoid malignancy is the cancer that immunosuppression is best documented to raise in
people, so the weight has to be above one. Two is a judgement, bounded below by the all-
tumour weight and above by the fact that even in transplant recipients most cancers are not
lymphomas.
"""


@dataclass(frozen=True)
class TumourType:
    """One tumour type's share, age shape and sensitivity to the two rapamycin channels."""

    name: str
    share_of_cancer_deaths: float
    median_age_at_death_years: float
    promotion_multiplier: float
    immune_multiplier: float
    transferable_immune_fraction: float
    basis: str

    def __post_init__(self) -> None:
        if not 0.0 < self.share_of_cancer_deaths <= 1.0:
            raise ValueError("share_of_cancer_deaths must lie in (0, 1]")
        if self.median_age_at_death_years <= 0.0:
            raise ValueError("median_age_at_death_years must be positive")


def lymphoma_promotion_multiplier(
    subtype_shares: Mapping[str, float] | None = None,
    sensitivity: Mapping[str, float] | None = None,
) -> float:
    """Weight the subtype mTORC1 sensitivities by how common each subtype is.

    A breed that runs to high-grade T-cell lymphoma sits in the subtype where mTOR inhibition
    is mechanistically most plausible as protective, and a breed that runs to B-cell sits in
    the one where it is least. Pass ``subtype_shares`` to score a particular breed.
    """
    shares = dict(subtype_shares or LYMPHOMA_SUBTYPES)
    table = dict(sensitivity or LYMPHOMA_SUBTYPE_MTOR_SENSITIVITY)
    total = sum(shares.values())
    if total <= 0.0:
        raise ValueError("subtype shares must sum above zero")
    return float(sum(shares[k] * table.get(k, 1.0) for k in shares) / total)


def canine_lymphoma_type(
    *,
    subtype_shares: Mapping[str, float] | None = None,
    ebv_positive_fraction: float = PTLD_EBV_POSITIVE_FRACTION,
    immune_multiplier: float = LYMPHOID_IMMUNE_SURVEILLANCE_MULTIPLIER,
) -> TumourType:
    """Build the canine lymphoma tumour type, optionally for a breed's own subtype mix."""
    if not 0.0 <= ebv_positive_fraction <= 1.0:
        raise ValueError("ebv_positive_fraction must lie in [0, 1]")
    return TumourType(
        name="lymphoma",
        share_of_cancer_deaths=CANINE_LYMPHOMA_SHARE_OF_CANCER_DEATHS,
        median_age_at_death_years=CANINE_LYMPHOMA_MEDIAN_AGE_AT_DEATH_YEARS,
        promotion_multiplier=lymphoma_promotion_multiplier(subtype_shares),
        immune_multiplier=immune_multiplier,
        # Only the non-viral share of the transplant mechanism carries to a dog.
        transferable_immune_fraction=1.0 - ebv_positive_fraction,
        basis=(
            "share from Agria lymphosarcoma codes; median age from Lewis 2018; promotion "
            "multiplier from the subtype pathway split (Elvers 2015, Owens 2024, Comazzi "
            "2018); transferable immune fraction from the EBV-negative share of PTLD "
            "(Luskin 2015) against zero evidence of a viral driver in dogs (Waugh 2015)"
        ),
    )


def _cause_specific_outcome(
    ages: npt.NDArray[np.float64],
    target: npt.NDArray[np.float64],
    others: npt.NDArray[np.float64],
) -> tuple[float, float]:
    """Lifetime probability of dying of one cause, and the median age at that death."""
    total = target + others
    dx = float(ages[1] - ages[0])
    cumulative = np.cumsum(total) * dx
    survival = np.exp(-cumulative)
    density = target * survival
    share = float(_trapz(density, dx))
    if share <= 0.0:
        return 0.0, float("nan")
    running = np.cumsum(density) * dx
    half = 0.5 * running[-1]
    index = int(np.searchsorted(running, half))
    if index >= ages.size:
        return share, float(ages[-1])
    return share, float(ages[index])


def fit_lymphoid_component(
    dog: DogProfile,
    tumour: TumourType,
    *,
    lam_per_year: float = 3.0,
    steps_per_year: int = 24,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    float,
    CarcinogenesisParams,
]:
    """Split a dog's cancer hazard into a lymphoid and a solid part, in hazard space.

    Returns ``(ages, lymphoid_hazard, solid_hazard, noncancer_level, lymphoid_params)``.

    Two measured constraints pin the lymphoid part: its share of cancer deaths (16%) and its
    median age at death (7.96 years, against 10.33 all-cause). Two free parameters answer
    them - the level, which sets the share, and the clone net growth rate, which sets how
    early the deaths fall.

    The fitted net growth comes out NEGATIVE, and that is the substantive finding of this
    layer rather than a fitting artefact. Scaling any component of an expanding-clone hazard
    cannot produce an early median, because the shape is the same at every level: scaled to
    16%, an all-cancer-shaped hazard still has its median at 12.4 years. Working the shapes
    out directly, a hazard flat in age gives a median of 7.6 years and one with zero clone net
    growth gives 8.7, so the measured 7.96 sits between them and requires clones that are
    cleared slightly faster than they divide.

    That is a sensible thing for lymphoid tissue specifically. Most initiated lymphocyte
    clones die rather than expand - negative selection and activation-induced death are the
    normal fate of an unselected clone - so malignancy arises from a pool that turns over
    instead of accumulating. It is also what makes lymphoma's age curve flat, which is what
    Fleming 2011 measured across 74,556 dogs: the risk of death rose with age for
    cardiovascular, endocrine and urogenital causes "but not because of hematopoietic" ones.
    A flat hazard against a rising competing hazard collects its deaths early, which is the
    mechanism by which lymphoma kills two and a half years before the average tumour.

    It has a direct consequence for the rapamycin question, and it is not the convenient one:
    a drug acting on the clone division rate has LESS exponential leverage on a pool that is
    not expanding, because there is no exponent for it to work on. The lymphoid promotion
    channel is therefore weaker than the all-tumour one, before any lineage multiplier is
    applied. Whether rapamycin still comes out protective for lymphoma depends on that
    against the raised immune cost, which is the thing worth computing.
    """
    params, level = baseline_params(dog, lam_per_year=lam_per_year, steps_per_year=steps_per_year)
    horizon = dog.expected_lifespan_years * 2.2
    ages, total_cancer = hazard_curve(params, horizon_years=horizon, steps_per_year=steps_per_year)
    slope = noncancer_slope(dog.weight_kg)
    other = _noncancer_hazard(ages, level, slope=slope)
    cancer_share, _ = _cause_specific_outcome(ages, total_cancer, other)
    target_share = tumour.share_of_cancer_deaths * cancer_share

    def shaped(net_growth: float) -> npt.NDArray[np.float64]:
        trial = CarcinogenesisParams(
            nu_per_year=params.nu_per_year,
            lam_per_year=params.lam_per_year,
            mu2_per_year=params.mu2_per_year,
            net_growth_per_year=net_growth,
        )
        _, hazard = hazard_curve(trial, horizon_years=horizon, steps_per_year=steps_per_year)
        return hazard

    def share_scale(shape: npt.NDArray[np.float64]) -> float:
        """Factor on a hazard shape that makes its cause-specific share hit the target."""
        low, high = 1e-12, 1e6
        for _ in range(60):
            mid = math.sqrt(low * high)
            trial = mid * shape
            share, _ = _cause_specific_outcome(
                ages, trial, other + np.maximum(total_cancer - trial, 0.0)
            )
            if share < target_share:
                low = mid
            else:
                high = mid
        return float(math.sqrt(low * high))

    def scaled_to_share(shape: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        # Deliberately not clipped to the all-tumour hazard. A flat lymphoid hazard exceeds it
        # in the first year or two, because the all-tumour MVK curve starts from essentially
        # zero at birth while real canine lymphoma does not - the youngest case in the
        # reference cohort was eight months old. The model's early-age exponent is already a
        # known mismatch (about 2.0 against the 3 that four rate-limiting stages imply), so
        # clipping to it would be enforcing the weaker of the two curves. The absolute hazards
        # there are tiny and almost no deaths fall in that window, but clipping also broke the
        # correspondence between the fitted curve and the parameters that generate it, which
        # is what the drug effect has to be run through.
        return share_scale(shape) * shape

    # Lower net growth flattens the hazard, which moves the deaths earlier.
    low, high = -0.60, params.net_growth_per_year
    best = scaled_to_share(shaped(low))
    net_growth = low
    for _ in range(30):
        mid = 0.5 * (low + high)
        candidate = scaled_to_share(shaped(mid))
        _, median = _cause_specific_outcome(
            ages, candidate, other + np.maximum(total_cancer - candidate, 0.0)
        )
        if math.isnan(median) or median > tumour.median_age_at_death_years:
            high = mid
        else:
            low = mid
        best, net_growth = candidate, mid
    lymphoid = best
    solid = np.maximum(total_cancer - lymphoid, 0.0)
    # The hazard is linear in the initiated-cell supply, so the share factor folds into nu
    # exactly. Returning real parameters rather than only a curve is what lets the effect of a
    # drug be run through the same solver as the all-tumour path instead of approximated.
    lymphoid_params = CarcinogenesisParams(
        nu_per_year=params.nu_per_year * share_scale(shaped(net_growth)),
        lam_per_year=params.lam_per_year,
        mu2_per_year=params.mu2_per_year,
        net_growth_per_year=net_growth,
    )
    return ages, lymphoid, solid, level, lymphoid_params


def lymphoma_risk(
    dog: DogProfile,
    effect: AgentOncoEffect,
    *,
    exposure: ExposureProfile | None = None,
    tumour: TumourType | None = None,
    lam_per_year: float = 3.0,
    steps_per_year: int = 24,
    immune_channel: bool = False,
    rejuvenation_gain: float = 0.35,
    suppression_loss: float = 0.60,
) -> tuple[float, float, dict[str, float]]:
    """Score one agent against the lymphoid component alone.

    Returns ``(baseline_lymphoma_death_probability, treated_probability, channel_effects)``.

    The lymphoid channels differ from the all-tumour ones in three ways, and they do not all
    favour the same answer:

      * Promotion is weighted by the subtype mTORC1 sensitivities, which is slightly BELOW
        one across all breeds because two thirds of canine lymphoma is B-cell and the B-cell
        side runs on TRAF3 and non-canonical NF-kB rather than on mTOR.
      * Promotion also has less leverage to begin with, because the fitted lymphoid clone net
        growth is negative - a drug that slows clone division has no exponent to work on when
        the pool is not expanding.
      * The immune clearance weight is doubled, because lymphoid malignancy is the cancer that
        immunosuppression is best documented to raise. But the LOSS arm of it is then cut to
        the EBV-negative share of post-transplant lymphoproliferative disease, because the
        virus-rescued lesion that the transplant warning describes has no counterpart in a
        dog: EBV qPCR was negative in 0 of 111 canine lymphoma tissues, EBER in situ
        hybridisation in 0 of 10 and degenerate herpesvirus PCR in 0 of 112. The gain arm
        keeps the full lymphoid weight, because an improvement in immune function from
        intermittent mTOR inhibition is not virus-dependent.
    """
    tumour = tumour or canine_lymphoma_type()
    ages, lymphoid, solid, level, lymphoid_params = fit_lymphoid_component(
        dog, tumour, lam_per_year=lam_per_year, steps_per_year=steps_per_year
    )
    other = _noncancer_hazard(ages, level, slope=noncancer_slope(dog.weight_kg))

    effects = dict(effect.as_mapping())
    effects["promotion"] *= tumour.promotion_multiplier
    if immune_channel and exposure is not None:
        weight = dog.immune_clearance_weight() * tumour.immune_multiplier
        gain = rejuvenation_gain * exposure.mtorc1_engagement
        gain *= (1.0 - exposure.lymphocyte_suppression) ** 2
        loss = suppression_loss * exposure.lymphocyte_suppression
        loss *= tumour.transferable_immune_fraction
        effects["clearance"] += weight * (gain - loss)

    baseline, _ = _cause_specific_outcome(ages, lymphoid, other + solid)
    # Run the channel changes through the same solver the all-tumour path uses, rather than
    # through a closed form. A first version of this used the steady-state pool size as a
    # shortcut and got the relative weight of the two channels wrong, because a subcritical
    # clone pool's size goes as 1 / (clearance - division) and the fitted lymphoid pool sits
    # only just subcritical - so a modest cut in clearance can tip it into true expansion, and
    # no algebraic ratio captures that. It is exactly the regime the question is about, so it
    # has to be solved rather than approximated.
    _, treated_hazard = hazard_curve(
        lymphoid_params,
        horizon_years=float(ages[-1]),
        steps_per_year=steps_per_year,
        effects=effects,
        effects_from_year=dog.effective_age_years,
    )
    treated, _ = _cause_specific_outcome(ages, treated_hazard, other + solid)
    return float(baseline), float(treated), effects


# ---------------------------------------------------------------------------
# Vitamin E, reworked
# ---------------------------------------------------------------------------
#
# The first version of this term charged a flat harm from any vitamin E dose, scaled against
# SELECT's dose compared PER KG to a human. Applied to a dog eating an ordinary complete diet
# it said the FOOD was carrying most of the effect, which is a reductio: commercial dog foods
# range about sixfold in vitamin E and nobody has reported canine cancer tracking that range.
# Four things were wrong, and they do not all push the same way.
#
#   1. HUMAN-TO-DOG SCALING WAS LINEAR IN BODY WEIGHT. Interspecies dose equivalence goes by
#      metabolic rate, not mass. A smaller animal turns over more per kg, so the same mg/kg is
#      a smaller dose to a dog than to a human. Now scaled by body weight to the 0.75, which
#      also makes the threshold depend on the dog's size - a small dog tolerates more per kg.
#
#   2. THERE WAS NO BENEFICIAL REGION. Vitamin E is an essential nutrient before it is
#      anything else, and deficiency causes exactly the oxidative membrane and DNA damage that
#      the initiation channel represents. So the protective arm has to saturate AT the
#      requirement, and only the excess above it can buy the promotion and clearance harms.
#      That produces a genuine U-shape with its minimum near the requirement, which is both
#      what the biology says and what the low-dose arm of ATBC hints at.
#
#   3. THE REQUIREMENT IS NOT A CONSTANT. Polyunsaturated fat consumes tocopherol during
#      membrane peroxidation, so a dog on fresh food with added fish oil genuinely needs more.
#      Part of a high-vitamin-E recipe is paying for its own fat, not suppressing the
#      oxidative pressure that culls initiated clones.
#
#   4. THE MAGNITUDE CAME FROM ONE ORGAN. SELECT raised PROSTATE cancer 17%; total cancer
#      across all sites was not significantly raised, and ATBC's alpha-tocopherol arm gave
#      lung cancer RR 0.99 (0.87-1.13). The mechanism itself does look general - the promotion
#      findings span mouse lung, mouse melanoma and human prostate - but a coefficient fitted
#      to the one significant single-organ result and then applied to every tumour cannot also
#      satisfy the all-site null. Both readings are now carried explicitly instead of the
#      harmful one being silently assumed.

NRC_DOG_VITAMIN_E_MG_PER_1000_KCAL = 7.5
"""NRC 2006 recommended allowance for adult dogs at maintenance, mg alpha-tocopherol."""

DOG_MAINTENANCE_KCAL_PER_KG_075 = 110.0
"""Maintenance energy for an adult dog, kcal per kg of body weight to the 0.75 per day."""

VITAMIN_E_MG_PER_G_PUFA = 0.6
"""Extra alpha-tocopherol needed per gram of polyunsaturated fat.

The conventional range is 0.5 to 1.0 mg per gram. Held near the bottom, because the high end
would excuse more of a rich recipe's vitamin E as nutritionally spoken for and that is the
direction that flatters the food.
"""

SELECT_HUMAN_KG = 86.3
SELECT_ALPHA_TE_MG_DAY = 180.0
"""SELECT's 400 IU/day of all-rac-alpha-tocopheryl acetate, as alpha-tocopherol equivalents."""

SELECT_ALL_CANCER_HR = 1.07
SELECT_ALL_CANCER_HR_BOUNDS = (0.96, 1.19)
"""SELECT's vitamin E arm, ALL cancers combined: HR 1.07, 99% CI 0.96-1.19, P = .13.

1,190 events against 1,108 on placebo (Klein 2011, JAMA 306:1549-56, Table 5). This is the
number the vitamin E term is now calibrated to, and using it rather than the prostate result
is the main correction. Three reasons it is the right anchor:

  * It is the endpoint this model actually represents. The model computes a cancer-death
    probability over all tumours; the prostate figure answers a different question.
  * It is not a null that forces the effect to zero. The point estimate sits in the harmful
    direction, and lung (HR 1.11) and colorectal (HR 1.09) both nudge the same way, so the
    mechanism does look general - which the mouse work supports, since those findings are in
    lung and melanoma, not prostate.
  * It comes with an interval, so the band is measured instead of invented. The lower bound
    of 0.96 means a small protective all-site effect is not excluded, and that bound is
    carried rather than hidden.

The prostate-specific HR of 1.17 is kept as the single-organ worst case. It cannot be the
all-tumour coefficient, because a coefficient fitted to it and applied to every site would
contradict the all-site measurement from the same trial and the same participants.
"""

CANINE_PROSTATE_SHARE_OF_TUMOURS = 0.006
"""Prostate tumours as a share of canine neoplasia.

Canine prostate carcinoma is rare and most pet dogs are neutered, which removes the androgen
drive the human finding depends on. Retained only to show why the prostate reading cannot
simply be transferred to a dog, not used as a scaling factor.
"""


def metabolic_dose_equivalent(
    mg_per_kg_day: float, *, from_kg: float, to_kg: float, exponent: float = 0.75
) -> float:
    """Convert a dose per kg between species by metabolic rate rather than by mass.

    A dose that is ``mg_per_kg_day`` in an animal of ``from_kg`` is the same physiological
    dose at this many mg/kg/day in an animal of ``to_kg``. Because the exponent is below one,
    the smaller animal's equivalent is LARGER per kg: SELECT's 2.09 mg/kg in an 86 kg man is
    3.2 mg/kg in a 16 kg dog and 2.7 mg/kg in a 30 kg dog.
    """
    if from_kg <= 0.0 or to_kg <= 0.0:
        raise ValueError("body weights must be positive")
    total = mg_per_kg_day * from_kg
    return float(total * (to_kg / from_kg) ** exponent / to_kg)


FRESH_FOOD_KCAL_PER_G_DRY_MATTER = 4.84
"""Energy density of a fresh/gently-cooked dog food, kcal per g of dry matter.

Measured from JustFoodForDogs' own label, which gives vitamin E both per kg of dry
matter and per 1000 kcal; the ratio of the two columns is the density. Six recipes give
4.44 to 5.87, mean 4.84. Higher than a dry kibble because the fat fraction is higher.
"""


def diet_dose_mg_per_kg_day(
    *,
    weight_kg: float,
    iu_per_kg_dry_matter: float | None = None,
    iu_per_1000_kcal: float | None = None,
    kcal_per_g_dry_matter: float = FRESH_FOOD_KCAL_PER_G_DRY_MATTER,
    kcal_per_kg_075: float = DOG_MAINTENANCE_KCAL_PER_KG_075,
) -> float:
    """Give what a diet supplies, in mg alpha-TE per kg body weight per day.

    A dog eats to its energy requirement, not to a fixed weight of food, so intake is
    derived from maintenance energy rather than from an assumed grams-per-kg figure. The
    older convention of 20 g of dry matter per kg of body weight a day implies about 1.75
    times a real maintenance intake at this energy density, and inflated every dietary
    figure by that factor.

    Give the label's figure on either basis. Per 1000 kcal is preferred where the label
    carries it, because it needs no energy density and so drops one assumption.
    """
    if (iu_per_kg_dry_matter is None) == (iu_per_1000_kcal is None):
        raise ValueError("give exactly one of iu_per_kg_dry_matter, iu_per_1000_kcal")
    kcal = kcal_per_kg_075 * weight_kg**0.75
    if iu_per_1000_kcal is None:
        assert iu_per_kg_dry_matter is not None
        iu_per_1000_kcal = iu_per_kg_dry_matter / kcal_per_g_dry_matter
    iu_day = iu_per_1000_kcal * kcal / 1000.0
    return float(iu_day * VITAMIN_E_IU_TO_ALPHA_TE_MG / weight_kg)


def dog_vitamin_e_requirement(weight_kg: float, *, pufa_g_per_kg_day: float = 0.0) -> float:
    """Give a dog's alpha-tocopherol requirement, in mg/kg body weight/day.

    Raised by polyunsaturated fat intake, because peroxidation of membrane PUFA consumes
    tocopherol. A dog on fresh food with added fish oil genuinely needs more, so part of a
    high-vitamin-E recipe is paying for its own fat rather than acting on tumour clearance.
    """
    if weight_kg <= 0.0:
        raise ValueError("weight_kg must be positive")
    if pufa_g_per_kg_day < 0.0:
        raise ValueError("pufa_g_per_kg_day must not be negative")
    kcal = DOG_MAINTENANCE_KCAL_PER_KG_075 * weight_kg**0.75
    base = NRC_DOG_VITAMIN_E_MG_PER_1000_KCAL * kcal / 1000.0 / weight_kg
    return float(base + VITAMIN_E_MG_PER_G_PUFA * pufa_g_per_kg_day)


def vitamin_e_channels(
    dose_mg_per_kg_day: float,
    *,
    weight_kg: float,
    pufa_g_per_kg_day: float = 0.0,
    target_hr: float = SELECT_ALL_CANCER_HR,
) -> dict[str, float]:
    """Cancer channels for a vitamin E intake, with a beneficial region below the requirement.

    ``target_hr`` is the all-cancer hazard ratio the harm arm is sized against. It defaults to
    SELECT's measured 1.07; pass the ends of its 99% interval, 0.96 and 1.19, for the band.

    Below the requirement the protective initiation arm is in play and nothing else is: that
    is a deficiency being corrected. Above it, the excess buys promotion and loss of clearance
    on the saturating curve, measured against the metabolically scaled trial dose.
    """
    if dose_mg_per_kg_day < 0.0:
        raise ValueError("dose must not be negative")
    requirement = dog_vitamin_e_requirement(weight_kg, pufa_g_per_kg_day=pufa_g_per_kg_day)
    anchor = metabolic_dose_equivalent(
        SELECT_ALPHA_TE_MG_DAY / SELECT_HUMAN_KG, from_kg=SELECT_HUMAN_KG, to_kg=weight_kg
    )
    # Protective arm: deficiency correction, complete at the requirement.
    sufficiency = min(1.0, dose_mg_per_kg_day / requirement) if requirement > 0.0 else 1.0
    # Harmful arm: only the excess counts, against the trial's own excess.
    excess = max(0.0, dose_mg_per_kg_day - requirement)
    anchor_excess = max(anchor - requirement, 1e-9)
    half = DOSE_RESPONSES["031-vitamin-e"].half_saturating_mg_per_kg_day
    saturation = excess / (excess + half)
    anchor_saturation = anchor_excess / (anchor_excess + half)
    harm = saturation / max(anchor_saturation, 1e-12)
    harm *= calibrate_vitamin_e_harm(round(target_hr, 4), weight_kg=round(weight_kg, 2))
    return {
        "initiation": -0.014 * sufficiency,
        "promotion": 0.024 * harm,
        "clearance": -0.030 * harm,
        "conversion": 0.0,
    }


@lru_cache(maxsize=256)
def calibrate_vitamin_e_harm(
    target_hr: float = SELECT_ALL_CANCER_HR,
    *,
    weight_kg: float = 30.0,
    age_years: float = 10.0,
    lam_per_year: float = 3.0,
) -> float:
    """Scale on the vitamin E harm channels that reproduces a measured all-cancer hazard ratio.

    Bisected so that a dog given the metabolically scaled equivalent of SELECT's dose, over
    and above its requirement, shows that trial's all-cancer hazard ratio. The curated
    coefficients become a shape and this fixes their size against a measurement, in the same
    way rapamycin's promotion coefficient is fixed against Knoll's malignancy hazard ratio.

    A target at or below 1.0 returns 0.0: the harm arm is switched off rather than inverted,
    because a protective all-site effect would be the deficiency arm's business, not this one.
    """
    if target_hr <= 1.0:
        return 0.0
    dog = DogProfile(weight_kg=weight_kg, age_years=age_years)
    shape = {"promotion": 0.024, "clearance": -0.030}
    low, high = 0.0, 40.0
    for _ in range(40):
        mid = 0.5 * (low + high)
        ratio = hazard_ratio(
            dog,
            {channel: mid * value for channel, value in shape.items()},
            window_years=5.0,
            lam_per_year=lam_per_year,
        )
        if ratio < target_hr:
            low = mid
        else:
            high = mid
    return float(0.5 * (low + high))


def load_onco_knowledge(path: Path | None = None) -> dict[str, Any]:
    """Load the curated per-agent cancer-channel knowledge file."""
    with (path or _KNOWLEDGE).open(encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def derive_effects(
    annotations: Mapping[str, Mapping[str, Any]],
    *,
    curated: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, AgentOncoEffect]:
    """Build a cancer-channel effect for every annotated agent.

    A curated entry wins over the derived one, because a curated entry carries a specific
    carcinogenesis finding - a mutagenicity assay, a tumour-promotion experiment, a hormone
    dependence - that the mechanism graph does not encode. Everything else falls back to the
    graph, which keeps the whole catalogue covered rather than only the agents someone has
    written up.
    """
    curated = curated or {}
    out: dict[str, AgentOncoEffect] = {}
    for agent_id, record in annotations.items():
        targets = record.get("targets") or []
        derived = channel_effects_from_targets(targets)
        if agent_id in curated:
            entry = curated[agent_id]
            channels = entry.get("channels", {})
            merged = {ch: float(channels.get(ch, derived[ch])) for ch in CHANNELS}
            out[agent_id] = AgentOncoEffect(
                agent_id=agent_id,
                basis=str(entry.get("basis", "curated")),
                notes=tuple(str(n) for n in entry.get("notes", ())),
                initiation=merged["initiation"],
                promotion=merged["promotion"],
                clearance=merged["clearance"],
                conversion=merged["conversion"],
            )
        else:
            out[agent_id] = AgentOncoEffect(
                agent_id=agent_id,
                basis="derived",
                initiation=derived["initiation"],
                promotion=derived["promotion"],
                clearance=derived["clearance"],
                conversion=derived["conversion"],
            )
    for agent_id, entry in curated.items():
        if agent_id in out:
            continue
        channels = entry.get("channels", {})
        out[agent_id] = AgentOncoEffect(
            agent_id=agent_id,
            basis=str(entry.get("basis", "curated")),
            notes=tuple(str(n) for n in entry.get("notes", ())),
            initiation=float(channels.get("initiation", 0.0)),
            promotion=float(channels.get("promotion", 0.0)),
            clearance=float(channels.get("clearance", 0.0)),
            conversion=float(channels.get("conversion", 0.0)),
        )
    return out


# --------------------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CancerRiskResult:
    """What an agent does to one dog's chance of dying of cancer."""

    agent_id: str
    baseline_cancer_death_pct: float
    treated_cancer_death_pct: float
    baseline_median_lifespan_years: float
    treated_median_lifespan_years: float
    baseline_mean_lifespan_years: float = 0.0
    treated_mean_lifespan_years: float = 0.0
    effects: Mapping[str, float] = field(default_factory=dict)
    exposure: ExposureProfile | None = None
    basis: str = "derived"
    notes: tuple[str, ...] = ()

    @property
    def absolute_change_pct_points(self) -> float:
        """Change in lifetime cancer-death probability, in percentage points."""
        return self.treated_cancer_death_pct - self.baseline_cancer_death_pct

    @property
    def relative_change_pct(self) -> float:
        """Change in lifetime cancer-death probability, as a percentage of baseline."""
        if self.baseline_cancer_death_pct <= 0:
            return 0.0
        return 100.0 * self.absolute_change_pct_points / self.baseline_cancer_death_pct

    @property
    def median_lifespan_gain_months(self) -> float:
        """Change in median all-cause survival, in months.

        Almost always much smaller than the change in cancer risk suggests, and the gap is
        the point. Cancer hazard doubles every 1.73 years, so a hazard multiplier shifts the
        cancer curve by only ``ln(multiplier)`` over that rate, and the competing non-cancer
        hazard - doubling every 2.2 to 3.2 years depending on size - closes most of what that
        buys. An intervention started at an age already close to the breed median has almost
        no room left to move it at all: in this model a 30 kg dog started at 10 years gains
        0.2 months from halving its cancer hazard outright, and the same dog started at 7
        years gains 3 months from the weekly rapamycin effect.

        So a large reduction in cancer risk mostly changes *what the dog dies of*, not when,
        unless it starts early. Read this field alongside the risk change, never instead of
        it, and never report the risk change as a lifespan benefit.
        """
        return 12.0 * (self.treated_median_lifespan_years - self.baseline_median_lifespan_years)

    @property
    def mean_lifespan_gain_months(self) -> float:
        """Change in mean all-cause survival - life expectancy - in months.

        This is the field to report for an agent started late in life, and the median is the
        one to report for a lifelong one. The two diverge because the median is a local
        property of the survival curve at the 50th percentile, while the mean integrates the
        whole of it. A drug started at 10 years removes cancer deaths that nearly all fall
        *after* the median age, so it barely moves the median and still moves life
        expectancy: for a 30 kg dog on weekly rapamycin the median gain is 0.2 months and the
        mean gain 1.7.

        The lifetime cancer-death share does NOT by itself determine either. Inverting a
        share change into a hazard multiplier and reading a median shift off that assumes the
        hazard changed over the whole of life, which overstates a late intervention several
        fold.
        """
        return 12.0 * (self.treated_mean_lifespan_years - self.baseline_mean_lifespan_years)

    @property
    def conditional_gain_years(self) -> float:
        """Mean gain shared only among the dogs whose cancer death was actually averted.

        The population mean is small because most dogs were never going to die of this
        cancer. Spread over the few spared, the gain is in years.
        """
        spared = (self.baseline_cancer_death_pct - self.treated_cancer_death_pct) / 100.0
        if spared <= 0.0:
            return 0.0
        return self.mean_lifespan_gain_months / 12.0 / spared

    @property
    def direction(self) -> str:
        """``protective``, ``harmful`` or ``neutral`` at a one-point threshold."""
        if self.relative_change_pct <= -1.0:
            return "protective"
        if self.relative_change_pct >= 1.0:
            return "harmful"
        return "neutral"


def lifetime_outcomes(
    dog: DogProfile,
    *,
    effects: Mapping[str, float] | None = None,
    start_age_years: float | None = None,
    until_age_years: float | None = None,
    lam_per_year: float = 3.0,
    steps_per_year: int = 12,
) -> tuple[float, float, float]:
    """Cancer-death probability, and median and mean all-cause survival.

    ``until_age_years`` ends the exposure, for a course that was given for a period and then
    stopped. Note that the residual is not zero: clones that expanded or were culled while it
    ran are still there afterwards.

    Returns ``(cancer_death_probability, median_survival_years, mean_survival_years)``. Use
    the mean for anything acting late in life: see ``_outcome_shares``.
    """
    params, level = baseline_params(dog, lam_per_year=lam_per_year, steps_per_year=steps_per_year)
    combined = dict(effects or {})
    if combined:
        combined["promotion"] = combined.get("promotion", 0.0) + (
            dog.promotion_comorbidity_effect()
        )
    ages, cancer = hazard_curve(
        params,
        horizon_years=dog.horizon,
        steps_per_year=steps_per_year,
        effects=combined or None,
        effects_from_year=(
            start_age_years if start_age_years is not None else dog.effective_age_years
        ),
        effects_until_year=until_age_years,
        clones_at_birth=params.nu_per_year * max(0.0, dog.biological_age_offset_years),
    )
    other = _noncancer_hazard(ages, level, slope=noncancer_slope(dog.weight_kg))
    p_cancer, _p_other, median, mean = _outcome_shares(ages, cancer, other)
    return p_cancer, median, mean


def lifetime_cancer_risk(
    dog: DogProfile,
    *,
    effects: Mapping[str, float] | None = None,
    start_age_years: float | None = None,
    until_age_years: float | None = None,
    lam_per_year: float = 3.0,
    steps_per_year: int = 12,
) -> tuple[float, float]:
    """Lifetime cancer-death probability and median survival, as ``(probability, median)``.

    Kept for callers that want only these two. ``lifetime_outcomes`` also returns the mean.
    """
    p_cancer, median, _mean = lifetime_outcomes(
        dog,
        effects=effects,
        start_age_years=start_age_years,
        until_age_years=until_age_years,
        lam_per_year=lam_per_year,
        steps_per_year=steps_per_year,
    )
    return p_cancer, median


def cancer_risk(
    dog: DogProfile,
    effect: AgentOncoEffect,
    *,
    exposure: ExposureProfile | None = None,
    lam_per_year: float = 3.0,
    steps_per_year: int = 12,
    immune_channel: bool = False,
) -> CancerRiskResult:
    """Score one agent for one dog.

    When ``immune_channel`` is set and an ``exposure`` is given, the immune arm of the
    clearance channel is computed from the exposure profile and added. That path is for
    agents whose cancer-relevant effect depends on the *schedule* rather than only on the
    daily dose - rapamycin above all - and it is what makes weekly and daily dosing score
    differently for the same drug.
    """
    effects = effect.as_mapping()
    if immune_channel and exposure is not None:
        effects = dict(effects)
        effects["clearance"] += immune_clearance_effect(
            exposure, immune_weight=dog.immune_clearance_weight()
        )

    base_p, base_median, base_mean = lifetime_outcomes(
        dog, lam_per_year=lam_per_year, steps_per_year=steps_per_year
    )
    treated_p, treated_median, treated_mean = lifetime_outcomes(
        dog, effects=effects, lam_per_year=lam_per_year, steps_per_year=steps_per_year
    )
    return CancerRiskResult(
        agent_id=effect.agent_id,
        baseline_cancer_death_pct=100.0 * base_p,
        treated_cancer_death_pct=100.0 * treated_p,
        baseline_median_lifespan_years=base_median,
        treated_median_lifespan_years=treated_median,
        baseline_mean_lifespan_years=base_mean,
        treated_mean_lifespan_years=treated_mean,
        effects=effects,
        exposure=exposure,
        basis=effect.basis,
        notes=effect.notes,
    )


# Agents the ORDINARY DIET already supplies, with what a mid-range dog food gives. The
# model's baseline is fitted to dogs eating that food, so the diet's contribution is already
# inside the baseline and only the increment on top is chargeable.
#
# Deliberately short. An agent belongs here only where the dietary form is interchangeable
# with the supplemented one for the mechanism in question. NAC and GlyNAC are NOT here: the
# mouse experiment that anchors them gave NAC on top of a normal diet containing methionine
# and cysteine and still promoted tumours, so dietary sulfur amino acids demonstrably do not
# saturate that effect. It looks like an acute glutathione pulse, which food does not
# reproduce. Subtracting dietary protein there would be arithmetically tidy and wrong.
DIETARY_BASELINE_IU_PER_1000_KCAL = {"031-vitamin-e": 50.0}


def dietary_increment_scale(
    agent_id: str, *, weight_kg: float, supplement_mg_per_kg_day: float | None = None
) -> tuple[float, str]:
    """Scale an agent's channel terms for dose and for what the diet already supplies.

    Returns ``(scale, basis)``. The basis names which correction was applied, because the
    three cases differ by severalfold and a chart that mixes them is misleading.

    Dose scaling alone barely moves an antioxidant: half-saturation sits well below ordinary
    supplement doses, so a realistic dose is already near the top of the curve. What matters
    is the dietary baseline, and only for the agents the diet actually supplies.
    """
    if agent_id == "030-selenium":
        # Selenium is not a saturating curve but a ratio to SELECT's own excess, and a
        # complete diet already meets the requirement, so the whole supplement is excess.
        # It can land either side of 1.0 depending on the product, so it is only corrected
        # when a dose is actually given.
        if supplement_mg_per_kg_day is None:
            return 1.0, "undosed: selenium needs a product dose, and may scale either way"
        return (
            selenium_scale(supplement_mg_per_kg_day * 1000.0),
            "ratio to SELECT's selenium excess",
        )
    response = DOSE_RESPONSES.get(agent_id)
    if response is None:
        return 1.0, "undosed: no dose-response curve for this agent"
    dose = (
        supplement_mg_per_kg_day
        if supplement_mg_per_kg_day is not None
        else metabolic_dose_equivalent(
            response.anchor_dose_mg_per_kg_day, from_kg=SELECT_HUMAN_KG, to_kg=weight_kg
        )
    )
    iu = DIETARY_BASELINE_IU_PER_1000_KCAL.get(agent_id)
    if iu is None:
        return response.scale(dose), "dosed from zero: no interchangeable dietary source"
    diet = diet_dose_mg_per_kg_day(weight_kg=weight_kg, iu_per_1000_kcal=iu)
    increment = response.scale(diet + dose) - response.scale(diet)
    return increment, "increment over an ordinary diet"


def rank_agents(
    dog: DogProfile,
    effects: Mapping[str, AgentOncoEffect],
    *,
    exposures: Mapping[str, ExposureProfile] | None = None,
    lam_per_year: float = 3.0,
    steps_per_year: int = 12,
) -> list[CancerRiskResult]:
    """Score every agent for one dog, most protective first.

    An agent listed in ``exposures`` is scored through the schedule-dependent path: its
    curated channel effects are scaled by the mTORC1 engagement its schedule achieves and the
    immune arm of the clearance channel is computed from the same profile. Without that, a
    schedule-sensitive agent is scored at full target engagement, which for rapamycin
    overstates a weekly regimen by roughly threefold.
    """
    exposures = exposures or {}
    results = []
    for agent_id, eff in effects.items():
        exposure = exposures.get(agent_id)
        scaled = eff.scaled(exposure.mtorc1_engagement) if exposure is not None else eff
        results.append(
            cancer_risk(
                dog,
                scaled,
                exposure=exposure,
                lam_per_year=lam_per_year,
                steps_per_year=steps_per_year,
                immune_channel=exposure is not None,
            )
        )
    results.sort(key=lambda r: r.relative_change_pct)
    return results


#: Published dog pharmacokinetics for oral sirolimus, as two irreconcilable scenarios.
#:
#: The two sources disagree by about fivefold on exposure per mg/kg and twofold on
#: half-life, and both are oral dog whole blood, so species, route and matrix do not explain
#: it. Which one is right is the largest single lever in this model: under one, a weekly dose
#: engages mTORC1 at about 29% of maximum and barely touches lymphocyte proliferation; under
#: the other it engages mTORC1 almost fully and suppresses lymphocyte proliferation for most
#: of the week. Both are carried rather than averaged.
RAPAMYCIN_PK: dict[str, dict[str, Any]] = {
    "enteric_patent": {
        "cmax_ng_ml": 2.23,
        "half_life_h": 16.35,
        "source": (
            "Veterinary enteric-coated formulation, 0.15 mg/kg in 6 dogs: Cmax 2.23 +/- 0.99"
            " ng/mL, Tmax 1.83 h, AUC(last) 40.8 ng.h/mL, t1/2 16.35 h. Patent CA3165259A1,"
            " not peer reviewed. This is the formulation and dose the TRIAD trial uses."
        ),
    },
    "immediate_release": {
        "cmax_ng_ml": 12.6,
        "half_life_h": 38.7,
        "source": (
            "Larson et al. 2016, Am J Vet Res 77:65-71, doi 10.2460/ajvr.77.1.65. Five"
            " healthy hounds, immediate-release 0.1 mg/kg oral: Cmax 8.39 +/- 1.73 ng/mL,"
            " AUC(0-48) 140 ng.h/mL, t1/2 38.7 +/- 12.7 h. Scaled linearly to 0.15 mg/kg."
        ),
    },
}


def rapamycin_exposure(
    scenario: str = "enteric_patent",
    *,
    interval_h: float = 168.0,
    exposure_multiplier: float = 1.0,
) -> ExposureProfile:
    """Exposure profile for one oral sirolimus schedule under one published PK scenario."""
    pk = RAPAMYCIN_PK[scenario]
    return weekly_exposure_profile(
        cmax_ng_ml=float(pk["cmax_ng_ml"]),
        half_life_h=float(pk["half_life_h"]),
        interval_h=interval_h,
        exposure_multiplier=exposure_multiplier,
    )


def sweep_leverage(
    dog: DogProfile,
    effect: AgentOncoEffect,
    *,
    exposure: ExposureProfile | None = None,
    lam_values: Sequence[float] = (1.0, 3.0, 10.0, 30.0),
    immune_channel: bool = False,
) -> dict[float, float]:
    """Relative change in cancer risk across the gross-division-rate assumption.

    The net expansion of an initiated clone is the small difference between its division and
    loss rates, so the leverage of any promotion effect scales with the gross rate. No canine
    value for it exists, which is why the result is reported as a range over this sweep
    rather than as a single number.
    """
    return {
        lam: cancer_risk(
            dog,
            effect,
            exposure=exposure,
            lam_per_year=lam,
            immune_channel=immune_channel,
        ).relative_change_pct
        for lam in lam_values
    }


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------

# Knoll et al. (2014) BMJ 349:g6679, doi 10.1136/bmj.g6679. Individual-patient-data
# meta-analysis of 21 randomised trials, 5,876 kidney recipients: adjusted hazard ratio for
# any malignancy 0.60 (0.39-0.93) on sirolimus, 0.44 (0.30-0.63) for non-melanoma skin
# cancer. Exposure was CONTINUOUS DAILY oral sirolimus at immunosuppressive troughs, so this
# is the only randomised human estimate of what mTOR inhibition does to cancer incidence, and
# it points downwards even at the exposure that carries the label's lymphoma warning.
KNOLL_MALIGNANCY_HR = 0.60

# How much of that reduction is sirolimus acting on tumour promotion rather than the removal
# of the calcineurin inhibitor it replaced. The conversion subgroup, where a calcineurin
# inhibitor was withdrawn, shows a much larger effect (HR 0.34) than the de novo trials where
# both arms started on their assigned drug (HR 0.60), so part of the benefit is attributable
# to what was taken away. Half is the project default and the parameter is swept; attributing
# all of it to sirolimus would make the model more optimistic, not less.
SIROLIMUS_ATTRIBUTION = 0.5

# Reference regimen the human hazard ratio was observed under.
TRANSPLANT_REFERENCE: dict[str, float] = {
    "cmax_ng_ml": 18.0,
    "half_life_h": 62.0,
    "interval_h": 24.0,
}


def hazard_ratio(
    dog: DogProfile,
    effects: Mapping[str, float],
    *,
    window_years: float = 3.0,
    lam_per_year: float = 3.0,
    steps_per_year: int = 12,
) -> float:
    """Average cancer hazard ratio over a window after starting an agent."""
    params, _level = baseline_params(dog, lam_per_year=lam_per_year, steps_per_year=steps_per_year)
    start = dog.effective_age_years
    ages, base = hazard_curve(params, horizon_years=dog.horizon, steps_per_year=steps_per_year)
    _ages, treated = hazard_curve(
        params,
        horizon_years=dog.horizon,
        steps_per_year=steps_per_year,
        effects=effects,
        effects_from_year=start,
    )
    sel = (ages >= start) & (ages <= start + window_years)
    if not sel.any():
        return 1.0
    denom = float(np.mean(base[sel]))
    return float(np.mean(treated[sel]) / denom) if denom > 0 else 1.0


@lru_cache(maxsize=4096)
def _calibrate_cached(
    weight_kg: float,
    age_years: float,
    target_hr: float,
    attribution: float,
    immune_weight: float,
    lam_per_year: float,
    autophagy_clearance_gain: float,
) -> float:
    """Compute the cached core of :func:`calibrate_mtor_promotion`, keyed on rounded scalars."""
    return _calibrate(
        DogProfile(weight_kg=weight_kg, age_years=age_years),
        target_hr=target_hr,
        attribution=attribution,
        immune_weight=immune_weight,
        lam_per_year=lam_per_year,
        autophagy_clearance_gain=autophagy_clearance_gain,
    )


def calibrate_mtor_promotion(
    *,
    dog: DogProfile | None = None,
    target_hr: float = KNOLL_MALIGNANCY_HR,
    attribution: float = SIROLIMUS_ATTRIBUTION,
    immune_weight: float = 0.30,
    lam_per_year: float = 3.0,
    autophagy_clearance_gain: float = 0.05,
) -> float:
    """Solve for the promotion effect of full mTORC1 inhibition.

    The single free coefficient of the rapamycin arm. It is fixed by requiring that, under
    the regimen the human hazard ratio was measured on - continuous daily dosing at
    immunosuppressive troughs - the model reproduces that hazard ratio, net of the immune
    clearance the same regimen costs. The attribution parameter removes the share of the
    observed benefit that belongs to withdrawing the calcineurin inhibitor rather than to
    adding sirolimus.

    Everything the model then says about weekly dosing is an extrapolation from that one
    anchor, driven entirely by the exposure profile: the same coefficient, scaled by how much
    mTORC1 engagement the weekly schedule achieves, against a much smaller immune cost.
    """
    dog = dog or DogProfile(weight_kg=30.0, age_years=8.0)
    return _calibrate_cached(
        round(dog.weight_kg, 2),
        round(dog.age_years, 2),
        round(target_hr, 4),
        round(attribution, 3),
        round(immune_weight, 3),
        round(lam_per_year, 3),
        round(autophagy_clearance_gain, 4),
    )


def _calibrate(
    dog: DogProfile,
    *,
    target_hr: float,
    attribution: float,
    immune_weight: float,
    lam_per_year: float,
    autophagy_clearance_gain: float,
) -> float:
    """Bisection for the promotion coefficient; see :func:`calibrate_mtor_promotion`."""
    reference = weekly_exposure_profile(
        cmax_ng_ml=TRANSPLANT_REFERENCE["cmax_ng_ml"],
        half_life_h=TRANSPLANT_REFERENCE["half_life_h"],
        interval_h=TRANSPLANT_REFERENCE["interval_h"],
    )
    immune = immune_clearance_effect(reference, immune_weight=immune_weight)
    goal = math.exp(attribution * math.log(target_hr))

    def hr_for(coefficient: float) -> float:
        effects = {
            "promotion": coefficient * reference.mtorc1_engagement,
            "clearance": immune + autophagy_clearance_gain * reference.mtorc1_engagement,
        }
        return hazard_ratio(dog, effects, lam_per_year=lam_per_year)

    lo, hi = -0.60, 0.0
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if hr_for(mid) < goal:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def harm_probability(
    dog: DogProfile,
    *,
    scenario: str = "enteric_patent",
    interval_h: float = 168.0,
    draws: int = 400,
    seed: int = 20261224,
) -> dict[str, float]:
    """How often weekly rapamycin comes out cancer-harmful under the model's own uncertainty.

    The point of this routine is that the question "could there be harm we do not know
    about?" has a quantitative answer inside a mechanistic model: it is the share of the
    parameter space, consistent with what has been measured, in which the sign flips. The
    draws cover the five things that are genuinely not pinned down:

    * which published dog pharmacokinetics is right, a fivefold spread on exposure,
    * the gross clone division rate, which sets how much leverage a promotion effect has,
    * how much of the observed human cancer benefit belongs to sirolimus rather than to the
      calcineurin inhibitor it replaced - the pessimistic end of this attributes none of it
      to sirolimus, which removes the protective anchor entirely,
    * how much of initiated-cell clearance is immune-mediated, and
    * how much immune clearance full sustained suppression removes.

    Returns the share of draws that are harmful, and the quantiles of the relative change.
    """
    rng = np.random.default_rng(seed)
    scenarios = list(RAPAMYCIN_PK) if scenario == "both" else [scenario]
    changes: list[float] = []
    for _ in range(draws):
        pk = scenarios[int(rng.integers(len(scenarios)))]
        # Lognormal spread around the point estimate, wide enough to span the two sources.
        multiplier = float(np.round(np.exp(rng.normal(0.0, 0.55)), 2))
        # Quantised onto a grid so the calibration and baseline caches hit; the grid is
        # finer than the spread of the published values it stands in for.
        lam = float(np.round(np.exp(rng.uniform(np.log(1.0), np.log(30.0))) * 4.0) / 4.0)
        lam = max(lam, 1.0)
        attribution = float(np.round(rng.uniform(0.0, 1.0), 2))
        immune_weight = float(np.round(rng.uniform(0.10, 0.60), 2))
        suppression_loss = float(np.round(rng.uniform(0.30, 0.90), 2))

        coefficient = calibrate_mtor_promotion(
            attribution=attribution,
            immune_weight=immune_weight,
            lam_per_year=lam,
        )
        exposure = rapamycin_exposure(pk, interval_h=interval_h, exposure_multiplier=multiplier)
        effect = AgentOncoEffect(
            agent_id="142-rapamycin",
            promotion=coefficient * exposure.mtorc1_engagement,
            clearance=0.05 * exposure.mtorc1_engagement,
        )
        effects = effect.as_mapping()
        effects["clearance"] += immune_clearance_effect(
            exposure,
            immune_weight=immune_weight,
            suppression_loss=suppression_loss,
        )
        base_p, _ = lifetime_cancer_risk(dog, lam_per_year=lam)
        treated_p, _ = lifetime_cancer_risk(dog, effects=effects, lam_per_year=lam)
        changes.append(100.0 * (treated_p - base_p) / max(base_p, 1e-9))

    arr = np.asarray(changes)
    return {
        "draws": float(draws),
        "p_harmful": float(np.mean(arr > 1.0)),
        "p_protective": float(np.mean(arr < -1.0)),
        "p_neutral": float(np.mean(np.abs(arr) <= 1.0)),
        "median_relative_pct": float(np.median(arr)),
        "p05_relative_pct": float(np.percentile(arr, 5)),
        "p95_relative_pct": float(np.percentile(arr, 95)),
        "worst_relative_pct": float(np.max(arr)),
    }
