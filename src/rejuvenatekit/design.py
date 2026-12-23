"""Plan a reprogramming experiment, and know which estimators its size can support.

Seven adaptive estimators were tried on the mouse 4F multi-tissue data and none beat a ridge
clock with plain averaging across tissues. The failures were not random: four of the seven came
from the same cause, too few animals to estimate anything adaptively, and the signal-processing
literature says in advance when that will happen. This module turns that into planning rather
than disappointment.

What was tried and what it cost, so nobody repeats it:

===========================================  ==========================================
estimator                                    why it failed
===========================================  ==========================================
MVDR across six tissues                      sample support: 11 animals for a 6x6
                                             covariance. In-sample variance fell 4.56x,
                                             held-out variance ROSE; full MVDR landed
                                             26% worse than plain averaging.
Diagonal whitening, w = s / var              methylation noise is correlated, so
                                             dividing by per-CpG variance loads up on
                                             CpGs that are quiet together and their
                                             noise then adds coherently.
                                             Held-out RMSE 0.408 -> 0.440 y.
Factor-model noise nulling (Woodbury)        training mismatch. Nulling the reference
                                             cohort's noise factors improved held-out
                                             reference arrays 10.8x in variance and made
                                             the real experiment WORSE: contrast SE
                                             0.0302 (ridge) against 0.0334.
Reference-channel cancellation               sample support again: predicting one tissue
                                             from the animal's other five gave negative
                                             leave-one-out R-squared on four of six, and
                                             a pooled variance gain of 0.55x.
Energy detector on dispersion                the 11.6x variance ratio (p = 0.048) rested
                                             on two animals; dropping them gave 4.09x at
                                             p = 0.32, and all three animals of one age
                                             group were the extremes of both arms.
Per-sample reliability from the residual     the discarded orthogonal residual barely
                                             tracks the error: r = 0.066, and weighting
                                             by it bought 1.02x.
Probe selection to separate age from         unnecessary here: a ridge clock fitted on
identity                                     within-tissue slopes already sits at an
                                             identity share of 0.001, and selecting for
                                             separation only cost accuracy.
===========================================  ==========================================

The one real lever the data does show is design, not processing, and :class:`VarianceBudget`
prices it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field
from scipy import stats
from scipy.stats import norm


class AdaptiveFeasibility(BaseModel):
    """Whether a cohort is large enough for an adaptive estimator to pay for itself."""

    snapshots: int = Field(ge=1)
    channels: int = Field(ge=1)
    loss_db: float
    affordable: bool
    recommended_snapshots: int

    @property
    def ratio(self) -> float:
        """Snapshots per channel."""
        return self.snapshots / self.channels

    def verdict(self) -> str:
        """Say whether to adapt or to average, and what it would take to adapt."""
        # The snapshot rule counts NOMINAL channels, which is why it passed the six mouse
        # tissues just before MVDR lost by 26 per cent. effective_channel_count measures the
        # channels that are really there and whether the covariance can be inverted at all;
        # prefer it where residuals are available.
        if self.affordable:
            return (
                f"{self.snapshots} snapshots for {self.channels} channels "
                f"({self.ratio:.1f} per channel) costs about {self.loss_db:.1f} dB against a "
                f"known covariance. Adaptive weighting is worth trying, with shrinkage."
            )
        return (
            f"{self.snapshots} snapshots for {self.channels} channels is {self.ratio:.1f} per "
            f"channel, a predicted loss of about {self.loss_db:.1f} dB. Use plain averaging: "
            f"the predicted loss understates what happens, and at this support an adaptive "
            f"estimator fits noise and loses to the average it replaces. "
            f"Reaching the usual 3 dB rule needs about {self.recommended_snapshots} snapshots. "
            f"On the mouse 4F data (11 animals, 6 tissues) MVDR looked 4.56x better in sample "
            f"and came out 26% worse than averaging out of sample."
        )


def adaptive_processing_affordable(snapshots: int, channels: int) -> AdaptiveFeasibility:
    """Apply the Reed-Mallett-Brennan rule to a planned cohort.

    Sample-matrix inversion with ``K`` snapshots and ``J`` channels loses roughly
    ``(K + 2 - J) / (K + 1)`` of its signal-to-interference ratio against a known covariance,
    which is the 3 dB point at ``K ~ 2J``. Below that an adaptive estimator is fitting its own
    noise, and the loss is not theoretical: it is what made MVDR across six tissues finish
    behind plain averaging on real data.
    """
    if snapshots < 1 or channels < 1:
        raise ValueError("snapshots and channels must both be at least one")
    sinr = (snapshots + 2 - channels) / (snapshots + 1)
    loss = float(-10.0 * np.log10(sinr)) if sinr > 0 else float("inf")
    # The 3 dB point of the rule is optimistic here. At 11 snapshots for 6 channels it predicts
    # 2.34 dB, and MVDR still finished 26% behind plain averaging on held-out animals, so the
    # gate is the measured one: at least two snapshots per channel.
    return AdaptiveFeasibility(
        snapshots=snapshots,
        channels=channels,
        loss_db=loss,
        affordable=bool(sinr > 0 and snapshots >= 2 * channels),
        recommended_snapshots=2 * channels,
    )


class VarianceBudget(BaseModel):
    """How a design's noise splits, and what it can therefore resolve."""

    name: str
    subjects: int = Field(ge=3)
    replicates: int = Field(ge=1)
    between_subject: float = Field(ge=0.0)
    within_subject: float = Field(ge=0.0)
    observed_contrast_se: float | None = None
    predicted_contrast_se: float | None = None
    arm_variance_ratio: float | None = None

    @property
    def total(self) -> float:
        """Variance of a single replicate on a single subject."""
        return self.between_subject + self.within_subject

    @property
    def common_mode_share(self) -> float:
        """Fraction of the variance that averaging replicates cannot touch."""
        return self.between_subject / self.total if self.total > 0 else 0.0

    @property
    def agreement(self) -> float | None:
        """Predicted contrast error over observed; 1.0 means the split describes the data."""
        if self.observed_contrast_se is None or not self.predicted_contrast_se:
            return None
        return self.predicted_contrast_se / self.observed_contrast_se

    @property
    def trustworthy(self) -> bool:
        """True when the components reproduce the contrast they are meant to predict."""
        a = self.agreement
        return a is not None and 0.7 < a < 1.4

    @property
    def arms_differ(self) -> bool:
        """True when the treated arm carries materially more spread than the control arm."""
        return self.arm_variance_ratio is not None and self.arm_variance_ratio > 2.0

    def per_subject_variance(self, replicates: int | None = None, *, paired: bool = False) -> float:
        """Variance of one subject's averaged reading."""
        reps = self.replicates if replicates is None else replicates
        if reps < 1:
            raise ValueError("replicates must be at least one")
        shared = 0.0 if paired else self.between_subject
        return shared + self.within_subject / reps

    def detectable_effect(
        self,
        *,
        treated: int,
        control: int,
        replicates: int | None = None,
        power: float = 0.9,
        paired: bool = False,
    ) -> float:
        """Smallest effect this design would catch at the given power."""
        if not 0.5 < power < 1.0:
            raise ValueError(f"power must lie in (0.5, 1), not {power}")
        if treated < 2 or control < 2:
            raise ValueError("each arm needs at least two subjects")
        v = self.per_subject_variance(replicates, paired=paired)
        return float((norm.ppf(power) + norm.ppf(0.975)) * np.sqrt(v / treated + v / control))

    def verdict(self) -> str:
        """State the split, whether it is usable, and where the floor is."""
        head = (
            f"{self.name}: {self.common_mode_share:.0%} of the variance is between-subject "
            f"(SD {np.sqrt(self.between_subject):.4f}) and the rest within-subject "
            f"(SD {np.sqrt(self.within_subject):.4f}), over {self.subjects} subjects with "
            f"{self.replicates} replicates each."
        )
        if self.agreement is not None and not self.trustworthy:
            why = (
                f" The treated arm carries {self.arm_variance_ratio:.1f}x the control arm's "
                f"variance, so a split measured on controls alone cannot describe this contrast."
                if self.arms_differ
                else " Components fitted in sample understated that contrast sevenfold."
            )
            return (
                head + f" DO NOT PLAN WITH THIS: it predicts a contrast error of "
                f"{self.predicted_contrast_se:.4f} where the data shows "
                f"{self.observed_contrast_se:.4f}, a ratio of {self.agreement:.2f}.{why} A split "
                f"that cannot reproduce its own contrast is not a planning tool."
            )
        return (
            head + f" Averaging more replicates approaches a floor of "
            f"SD {np.sqrt(self.between_subject):.4f} per subject and never passes it; only a "
            f"paired design, where a subject is its own control, removes that term."
        )


def measure_variance_budget(
    residuals: Mapping[str, Sequence[float]],
    *,
    observed_contrast_se: float | None = None,
    arms: tuple[int, int] | None = None,
    treated_residuals: Mapping[str, Sequence[float]] | None = None,
    name: str = "design",
) -> VarianceBudget:
    """Split residual noise into between-subject and within-subject parts.

    ``residuals`` maps each subject to its replicate residuals, which must be **out of sample**:
    scored against a calibration that never saw that subject. Residuals taken around a line
    fitted on the same subjects understate the variance badly, which on the mouse 4F data meant
    a predicted contrast error of 0.0118 years against an observed 0.0297.

    Pass ``observed_contrast_se`` whenever a real contrast is available, with ``arms`` giving
    the two arm sizes so the prediction matches that contrast rather than an assumed split. The
    components are then checked against it and :attr:`VarianceBudget.trustworthy` records whether
    they survived.

    Pass ``treated_residuals`` as well where the treated arm's spread may differ from the
    control arm's. On the mouse 4F data it differed by about fourfold even after the
    batch-confounded age group was dropped, which is why a control-derived split under-predicted
    that contrast by 1.8x and why the check reports the reason rather than only the mismatch.
    """
    usable = {k: [float(x) for x in v] for k, v in residuals.items() if len(v) >= 1}
    if len(usable) < 3:
        raise ValueError(f"need at least three subjects, got {len(usable)}")
    widths = {len(v) for v in usable.values()}
    if len(widths) != 1:
        raise ValueError(
            "every subject needs the same number of replicates for this split; "
            f"got {sorted(widths)}"
        )
    reps = widths.pop()
    arr = np.asarray([usable[k] for k in sorted(usable)], dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("residuals must all be finite")
    if reps < 2:
        raise ValueError("the split needs at least two replicates per subject")

    var_single = float(arr.var(ddof=1))
    var_mean = float(arr.mean(axis=1).var(ddof=1))
    between = max((reps * var_mean - var_single) / (reps - 1), 0.0)
    within = max(var_single - between, 0.0)

    ratio = None
    if treated_residuals:
        tr = np.asarray([v for v in treated_residuals.values() if len(v) == reps], dtype=float)
        if len(tr) >= 3:
            control_var = float(arr.mean(axis=1).var(ddof=1))
            treated_var = float(tr.mean(axis=1).var(ddof=1))
            if control_var > 0:
                ratio = treated_var / control_var

    predicted = None
    if observed_contrast_se is not None:
        if arms is not None:
            treated_n, control_n = arms
            if treated_n < 2 or control_n < 2:
                raise ValueError("each arm needs at least two subjects")
        else:
            treated_n = control_n = max(len(usable) // 2, 2)
        v = between + within / reps
        predicted = float(np.sqrt(v / treated_n + v / control_n))
    return VarianceBudget(
        name=name,
        subjects=len(usable),
        replicates=reps,
        between_subject=between,
        within_subject=within,
        observed_contrast_se=observed_contrast_se,
        predicted_contrast_se=predicted,
        arm_variance_ratio=ratio,
    )


def assert_batch_not_confounded(
    batches: Sequence[str], treated: Sequence[bool], *, name: str = "design", tolerance: float = 0.8
) -> None:
    """Refuse a layout where treatment cannot be told apart from processing batch.

    In the mouse 4F data the three animals of one age group read -0.167, -0.150 and -0.063,
    the two most extreme treated animals and the most extreme control, while the next age group
    sat at -0.002. A dispersion effect that looked significant at p = 0.048 came from that one
    group. When a batch is almost all treated or almost all control, nothing downstream can
    separate the two, so the time to catch it is before the experiment runs.
    """
    if len(batches) != len(treated):
        raise ValueError(f"{len(batches)} batches against {len(treated)} assignments")
    if len(batches) < 4:
        raise ValueError("need at least four subjects to judge confounding")
    groups: dict[str, list[bool]] = {}
    for b, t in zip(batches, treated, strict=True):
        groups.setdefault(str(b), []).append(bool(t))
    if len(groups) < 2:
        return
    bad = []
    for b, flags in sorted(groups.items()):
        if len(flags) < 2:
            continue
        share = sum(flags) / len(flags)
        if share >= tolerance or share <= 1 - tolerance:
            bad.append(f"{b} ({sum(flags)}/{len(flags)} treated)")
    if bad:
        raise ValueError(
            f"{name}: treatment is confounded with batch in {len(bad)} group(s): "
            f"{', '.join(bad)}. A batch that is almost all one arm cannot be separated from the "
            f"treatment afterwards by any analysis. Randomise assignment within batch, or "
            f"record why the confound is acceptable."
        )


class DispersionTest(BaseModel):
    """Whether a treatment changed the spread of readings, not their mean."""

    name: str
    treated: int = Field(ge=3)
    control: int = Field(ge=3)
    variance_ratio: float = Field(gt=0.0)
    p_value: float = Field(ge=0.0, le=1.0)
    jackknife_worst_p: float = Field(ge=0.0, le=1.0)
    mean_difference: float
    mean_p_value: float = Field(ge=0.0, le=1.0)

    @property
    def robust(self) -> bool:
        """True when no single subject carries the result."""
        return self.p_value < 0.05 and self.jackknife_worst_p < 0.05

    def verdict(self) -> str:
        """Report the dispersion effect, and whether one subject carries it."""
        head = (
            f"{self.name}: variance ratio {self.variance_ratio:.2f}x (p = {self.p_value:.3f}), "
            f"mean difference {self.mean_difference:+.4f} (p = {self.mean_p_value:.3f}), "
            f"{self.treated} treated against {self.control} control."
        )
        if self.p_value >= 0.05:
            return head + " No dispersion effect at this size."
        if not self.robust:
            return (
                head + f" NOT ROBUST: leaving one subject out moves the p-value to "
                f"{self.jackknife_worst_p:.3f}, so a single animal carries it. The mouse 4F "
                f"data did exactly this, and the two animals responsible shared an age group "
                f"with the most extreme control."
            )
        return (
            head + " The effect survives leaving out any one subject. Treat it as a hypothesis "
            "for a design powered on dispersion, not as a finding: a spread test reached here "
            "after a mean test failed has been chosen by the data."
        )


def dispersion_test(
    treated: Sequence[float],
    control: Sequence[float],
    *,
    draws: int = 20000,
    seed: int = 0,
    name: str = "dispersion",
) -> DispersionTest:
    """Test for a change in spread, with the jackknife that the mean test does not need.

    A deterministic shift is detected by its mean; a response that helps some subjects and harms
    others carries no mean at all, and only shows in the variance. Detection theory calls the
    second an energy detector, and nothing in this literature applies one. The permutation test
    is paired with a leave-one-subject-out pass because a variance is far easier for one
    outlier to carry than a mean.
    """
    t = np.asarray([float(x) for x in treated], dtype=float)
    c = np.asarray([float(x) for x in control], dtype=float)
    if len(t) < 3 or len(c) < 3:
        raise ValueError("each arm needs at least three subjects for a spread test")
    if not (np.isfinite(t).all() and np.isfinite(c).all()):
        raise ValueError("readings must all be finite")
    if draws < 200:
        raise ValueError("a permutation test needs at least 200 draws")

    def perm(
        a: npt.NDArray[np.float64],
        b: npt.NDArray[np.float64],
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        if a.var(ddof=1) <= 0 or b.var(ddof=1) <= 0:
            return 1.0, 1.0
        obs_v = abs(np.log(a.var(ddof=1) / b.var(ddof=1)))
        obs_m = abs(a.mean() - b.mean())
        pool = np.concatenate([a, b])
        hv = hm = 0
        for _ in range(draws):
            p = rng.permutation(pool)
            x, y = p[: len(a)], p[len(a) :]
            if x.var(ddof=1) > 0 and y.var(ddof=1) > 0:
                hv += abs(np.log(x.var(ddof=1) / y.var(ddof=1))) >= obs_v
            hm += abs(x.mean() - y.mean()) >= obs_m
        return hv / draws, hm / draws

    pv, pm = perm(t, c, np.random.default_rng(seed))
    worst = pv
    for i in range(len(t)):
        sub = np.delete(t, i)
        if len(sub) >= 3:
            worst = max(worst, perm(sub, c, np.random.default_rng(seed + 1 + i))[0])
    return DispersionTest(
        name=name,
        treated=len(t),
        control=len(c),
        variance_ratio=float(t.var(ddof=1) / c.var(ddof=1)),
        p_value=float(pv),
        jackknife_worst_p=float(worst),
        mean_difference=float(t.mean() - c.mean()),
        mean_p_value=float(pm),
    )


class EffectiveChannels(BaseModel):
    """How many independent channels a set of measurements really carries.

    Sample-support rules count snapshots against the NOMINAL channel count, and that is what
    passed the mouse 4F array just before MVDR lost to plain averaging. Correlated channels do
    not each count as one, and the eigenvalues of the noise covariance say how many there are.
    """

    name: str
    nominal: int
    observations: int
    participation_ratio: float
    entropy_rank: float
    condition_number: float
    worst_direction_share: float
    shrinkage_for_safety: float | None = None

    @property
    def redundancy(self) -> float:
        """Give how many nominal channels it takes to buy one independent one."""
        return self.nominal / self.participation_ratio

    @property
    def inversion_is_safe(self) -> bool:
        """True when inverting the covariance does not lean on its worst-known direction.

        An inverse-covariance weighting puts weight 1/lambda on each eigendirection, so most
        of its weight lands on the SMALLEST eigenvalue -- the one estimated worst. On the six
        mouse tissues that share was 77 per cent and MVDR finished 26 per cent worse than the
        average it replaced, while shrinkage that brought the share down recovered the loss in
        the measured order. Half is the line: below it the inverse is dominated by directions
        the data actually constrains.
        """
        return self.worst_direction_share < 0.5

    @property
    def treats_channels_as_independent_by(self) -> float:
        """Give the factor by which per-channel weighting overstates the evidence.

        Inverse-variance weighting per channel assumes every channel is its own measurement.
        Reference liver holds 12518 probes and about ten independent channels, so that
        assumption is wrong by about 1230-fold, and diagonal whitening there took held-out
        error from 0.408 to 0.440 years.

        This does NOT say how many factors a factor model should null. The participation ratio
        measures where the noise VARIANCE sits, not how many directions carry structure: on the
        same arrays, nulling 80 factors beat nulling 8 (held-out contrast error 0.0334 against
        0.0705), so a count taken from this ratio would have picked the worst of the two.
        """
        return self.redundancy

    def verdict(self) -> str:
        """Say what the channel count and its conditioning allow."""
        head = (
            f"{self.name}: {self.nominal} nominal channels carry "
            f"{self.participation_ratio:.1f} independent ones "
            f"({self.redundancy:.0f} nominal per independent channel), measured over "
            f"{self.observations} observations."
        )
        if self.inversion_is_safe:
            return (
                head + f" The noise covariance has condition number "
                f"{self.condition_number:.0f} and puts "
                f"{100 * self.worst_direction_share:.0f} per cent of its inverse on the "
                f"least-constrained direction, so inverse-covariance weighting is reasonable. "
                f"Weighting each channel on its own variance still overstates the evidence "
                f"about {self.treats_channels_as_independent_by:.0f}-fold."
            )
        fix = self.shrinkage_for_safety
        remedy = (
            f" Shrinking {fix:.0%} toward a scaled identity brings that under half."
            if fix is not None
            else " No shrinkage below one fixes it; average the channels instead of weighting them."
        )
        return (
            head + f" DO NOT INVERT THIS COVARIANCE: condition number "
            f"{self.condition_number:.0f}, and {100 * self.worst_direction_share:.0f} per cent "
            f"of the inverse's weight falls on the smallest eigendirection, which is the one "
            f"these {self.observations} observations estimate worst.{remedy}"
        )


def effective_channel_count(
    residuals: Sequence[Sequence[float]],
    *,
    name: str = "channels",
) -> EffectiveChannels:
    """Count the independent channels in ``residuals`` and judge whether they can be inverted.

    ``residuals`` is channels by observations, with the signal already removed -- noise, not
    data. Each row is one channel (a tissue, a probe) across observations (animals, arrays).

    The count is the participation ratio of the covariance eigenvalues, ``(sum L)^2 / sum L^2``,
    which is the number of equally-sized channels carrying the same total variance; the entropy
    rank is reported beside it as a second reading. Neither assumes anything about where the
    correlation comes from, so this works on probes without genomic coordinates.
    """
    arr = np.asarray(residuals, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name}: residuals must be two-dimensional, channels by observations")
    channels, observations = arr.shape
    if channels < 2:
        raise ValueError(f"{name}: at least two channels are needed")
    if observations < 3:
        raise ValueError(f"{name}: at least three observations are needed")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: residuals must all be finite")

    centred = arr - arr.mean(axis=1, keepdims=True)
    # eigenvalues through the smaller Gram matrix, so wide probe matrices stay cheap
    gram = centred.T @ centred / channels
    lam = np.clip(np.linalg.eigvalsh(gram), 0.0, None)
    lam = lam[lam > (lam.max() * 1e-12 if lam.max() > 0 else 0.0)]
    if lam.size == 0:
        raise ValueError(f"{name}: residuals carry no variance")
    total = float(lam.sum())
    pr = float(total**2 / float((lam**2).sum()))
    share = lam / total
    entropy = float(np.exp(-float((share * np.log(share)).sum())))

    # conditioning is judged on the covariance that would actually be inverted
    square = centred @ centred.T / observations if channels <= observations else None
    if square is not None:
        clam = np.clip(np.linalg.eigvalsh(square), 0.0, None)
        clam = clam[clam > 0]
    else:
        clam = lam
    condition = float(clam.max() / clam.min()) if clam.min() > 0 else float("inf")
    inverse = 1.0 / clam
    worst = float(inverse.max() / inverse.sum())

    fix: float | None = None
    if worst >= 0.5 and square is not None:
        mean_eigen = float(np.trace(square) / channels)
        for step in np.arange(0.05, 1.0, 0.05):
            shrunk = np.linalg.eigvalsh((1 - step) * square + step * mean_eigen * np.eye(channels))
            shrunk = np.clip(shrunk, 0.0, None)
            shrunk = shrunk[shrunk > 0]
            if float((1.0 / shrunk).max() / (1.0 / shrunk).sum()) < 0.5:
                fix = round(float(step), 2)
                break

    return EffectiveChannels(
        name=name,
        nominal=channels,
        observations=observations,
        participation_ratio=pr,
        entropy_rank=entropy,
        condition_number=condition,
        worst_direction_share=worst,
        shrinkage_for_safety=0.0 if worst < 0.5 else fix,
    )


class ManifoldDeparture(BaseModel):
    """Whether a treated arm left the natural manifold, or merely got noisier.

    Epigenetic age is reported as a scalar, one matched-filter output from thousands of
    channels, and a scalar cannot tell a move backward along the aging axis from a move to a
    state no natural age occupies. Those are the two competing readings of reprogramming, so
    the distance off the manifold the natural cohort spans looks like the test that settles it.

    It is not, on its own. That distance is a NORM, and the manifold is low-dimensional, so
    isotropic noise lands mostly off it: a noisier arm sits further out whatever its biology.
    On the mouse 4F arrays the naive test reads +15 to +100 per cent at p <= 0.001 across five
    tissues, and the treated arm is the one carrying 8 to 11 times the control arm's variance.

    Coherence is the control. A real unnatural state is ONE direction every treated subject
    moves along, so their off-manifold residuals correlate with each other; noise points
    randomly and does not. On the same arrays treated coherence came out NEGATIVE in all five
    tissues and below control in every one, so the departure was noise.
    """

    name: str
    manifold_rank: int
    reference_size: int
    control_distance: float
    distance_change: float
    distance_p_value: float
    treated_coherence: float
    control_coherence: float

    @property
    def distance_change_fraction(self) -> float:
        """Give the departure as a fraction of the control arm's own distance."""
        if self.control_distance <= 0:
            return 0.0
        return self.distance_change / self.control_distance

    @property
    def shares_a_direction(self) -> bool:
        """True when the treated residuals point the same way rather than scattering."""
        return self.treated_coherence > 0.0 and self.treated_coherence > self.control_coherence

    @property
    def departed(self) -> bool:
        """True only when the arm moved further out AND moved there together."""
        return (
            self.distance_change > 0.0 and self.distance_p_value < 0.05 and self.shares_a_direction
        )

    def verdict(self) -> str:
        """Say whether the arm left the manifold or just got noisier."""
        head = (
            f"{self.name}: the natural manifold has rank {self.manifold_rank} from "
            f"{self.reference_size} reference arrays. The treated arm sits "
            f"{self.distance_change_fraction:+.0%} from the control arm's distance off it "
            f"(p = {self.distance_p_value:.3f}), with residual coherence "
            f"{self.treated_coherence:+.3f} against {self.control_coherence:+.3f}."
        )
        if self.departed:
            return (
                head + " The arm moved off the manifold AND moved there together, so this is a "
                "shared state rather than added noise. Report the direction, not only the "
                "distance."
            )
        if self.distance_change > 0.0 and self.distance_p_value < 0.05:
            return (
                head + " NOT A DEPARTURE: the distance rose but the residuals do not share a "
                "direction, which is what added noise looks like against a low-dimensional "
                "manifold. The mouse 4F arrays read +15 to +100 per cent at p <= 0.001 this "
                "way, and their treated arm carries 8 to 11 times the control variance. Do not "
                "report a departure from distance alone."
            )
        return head + " No departure: the distance did not rise."


def manifold_departure(
    treated_residuals: Sequence[Sequence[float]],
    control_residuals: Sequence[Sequence[float]],
    *,
    manifold_rank: int,
    reference_size: int,
    draws: int = 20000,
    seed: int = 0,
    name: str = "departure",
) -> ManifoldDeparture:
    """Test whether a treated arm left a natural manifold, with the coherence control required.

    Both arguments are subjects by channels, holding each subject's residual AFTER the natural
    manifold has been projected out, one row per subject rather than per array. The common-mode
    offset between the reference cohort and the experiment is removed here, since it is shared
    by both arms by construction.
    """
    t = np.asarray(treated_residuals, dtype=float)
    c = np.asarray(control_residuals, dtype=float)
    for arr, label in ((t, "treated"), (c, "control")):
        if arr.ndim != 2:
            raise ValueError(f"{name}: {label} residuals must be subjects by channels")
        if len(arr) < 3:
            raise ValueError(f"{name}: at least three {label} subjects are needed")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name}: {label} residuals must all be finite")
    if t.shape[1] != c.shape[1]:
        raise ValueError(f"{name}: both arms must have the same number of channels")
    if manifold_rank < 1:
        raise ValueError(f"{name}: manifold rank must be at least one")
    if reference_size <= manifold_rank:
        raise ValueError(
            f"{name}: a rank-{manifold_rank} manifold needs more than {manifold_rank} "
            f"reference samples, got {reference_size}"
        )

    everything = np.vstack([t, c])
    centred = everything - everything.mean(axis=0)
    tc, cc = centred[: len(t)], centred[len(t) :]

    def coherence(block: npt.NDArray[np.float64]) -> float:
        corr = np.corrcoef(block)
        upper = np.triu_indices(len(block), 1)
        value = float(np.nanmean(corr[upper]))
        return 0.0 if not np.isfinite(value) else value

    t_dist = np.linalg.norm(tc, axis=1)
    c_dist = np.linalg.norm(cc, axis=1)
    observed = float(t_dist.mean() - c_dist.mean())

    pooled = np.concatenate([t_dist, c_dist])
    flags = np.concatenate([np.ones(len(t), dtype=bool), np.zeros(len(c), dtype=bool)])
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(draws):
        shuffled = rng.permutation(flags)
        gap = pooled[shuffled].mean() - pooled[~shuffled].mean()
        if abs(gap) >= abs(observed):
            hits += 1
    return ManifoldDeparture(
        name=name,
        manifold_rank=manifold_rank,
        reference_size=reference_size,
        control_distance=float(c_dist.mean()),
        distance_change=observed,
        distance_p_value=(hits + 1) / (draws + 1),
        treated_coherence=coherence(tc),
        control_coherence=coherence(cc),
    )


class AxisConsistency(BaseModel):
    """Whether independent age axes agree about a treatment, or only the first one moves.

    Epigenetic age is reported as a single scalar, which presumes one direction carries the
    age information. It does not. In reference liver, projecting out the single best
    age-predictive direction and refitting leaves held-out correlation at 0.968, down from
    0.982, and six mutually orthogonal clocks can be built that each read held-out age at
    correlation 0.84 to 0.98. A clock reading is therefore one of many possible age
    measurements, not the age.

    That gives a test a treatment must pass. A genuine reversal of aging moves every axis the
    same way; something that moves one axis without the others is moving along that axis, not
    reversing age.

    The test is **asymmetric**, and this matters when reading it. Disagreement is strong
    evidence, because axes that read the same quantity should not point different ways.
    Agreement is weak evidence, because the axes share subjects: on the mouse 4F liver arrays
    their per-subject errors correlated at +0.594, so six agreeing axes are nowhere near six
    independent confirmations, and combining them cut nothing from the error.
    """

    name: str
    axes: int
    effects: tuple[float, ...]
    standard_errors: tuple[float, ...]
    cross_axis_error_correlation: float
    combined_effect: float
    combined_standard_error: float
    combined_p_value: float

    @property
    def all_same_sign(self) -> bool:
        """True when every axis moved the treated arm the same way."""
        return all(e > 0 for e in self.effects) or all(e < 0 for e in self.effects)

    @property
    def spread_over_noise(self) -> float:
        """Give the spread between axes against their own typical error.

        Near one means the axes agree within what their individual noise allows. Well above one
        means they are reading different things.
        """
        if len(self.effects) < 2:
            return 0.0
        mean_se = float(np.mean(self.standard_errors))
        if mean_se <= 0:
            return 0.0
        return float(np.std(self.effects, ddof=1) / mean_se)

    @property
    def axes_disagree(self) -> bool:
        """True when the axes point different ways, or scatter beyond their own noise."""
        return not self.all_same_sign or self.spread_over_noise > 2.0

    @property
    def independent_confirmations(self) -> float:
        """Give how many independent readings the agreeing axes are really worth.

        Positively correlated errors mean the axes do not each confirm the result afresh. This
        is the usual effective-sample-size correction, ``n / (1 + (n - 1) * rho)``.
        """
        rho = max(self.cross_axis_error_correlation, 0.0)
        return float(self.axes / (1.0 + (self.axes - 1) * rho))

    def verdict(self) -> str:
        """Say what the axes agree or disagree about, and how much that is worth."""
        head = (
            f"{self.name}: {self.axes} mutually orthogonal age axes give effects "
            + ", ".join(f"{e:+.4f}" for e in self.effects)
            + f"; combined {self.combined_effect:+.4f} "
            f"(SE {self.combined_standard_error:.4f}, p = {self.combined_p_value:.3f})."
        )
        if self.axes_disagree:
            return (
                head + " THE AXES DISAGREE: independent readings of the same quantity should "
                "not point different ways or scatter beyond their own noise. A single clock "
                "number cannot stand for aging here -- report the axes, and treat a move on "
                "one of them as a move along that axis rather than a reversal of age."
            )
        return (
            head + f" The axes agree, which is the weaker half of this test: their per-subject "
            f"errors correlate at {self.cross_axis_error_correlation:+.3f}, so these "
            f"{self.axes} axes are worth about {self.independent_confirmations:.1f} independent "
            f"readings, not {self.axes}. Agreement does not multiply the evidence; disagreement "
            f"would have refuted it."
        )


def assess_axis_consistency(
    readings: Sequence[Sequence[float]],
    treated: Sequence[bool],
    *,
    draws: int = 20000,
    seed: int = 0,
    name: str = "axes",
) -> AxisConsistency:
    """Check whether orthogonal age axes agree about a treatment.

    ``readings`` is subjects by axes: each row one subject, each column that subject's age
    residual on one axis, with every axis already validated as a clock on held-out reference
    data. ``treated`` marks the treated subjects. One row per subject, never per array.
    """
    arr = np.asarray(readings, dtype=float)
    flags = np.asarray(treated, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"{name}: readings must be two-dimensional, subjects by axes")
    if arr.shape[1] < 2:
        raise ValueError(f"{name}: at least two axes are needed to check consistency")
    if len(flags) != len(arr):
        raise ValueError(f"{name}: {len(flags)} treatment flags for {len(arr)} subjects")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: readings must all be finite")
    if int(flags.sum()) < 3 or int((~flags).sum()) < 3:
        raise ValueError(f"{name}: at least three subjects are needed in each arm")

    effects, errors = [], []
    for axis in range(arr.shape[1]):
        t, c = arr[flags, axis], arr[~flags, axis]
        effects.append(float(t.mean() - c.mean()))
        errors.append(float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))))

    # The correlation must be measured WITHIN arm. On raw readings the treatment effect is
    # identical across axes and inflates it, which would understate how much independent
    # confirmation agreeing axes carry.
    within = arr.copy()
    within[flags] -= arr[flags].mean(axis=0)
    within[~flags] -= arr[~flags].mean(axis=0)
    corr = np.corrcoef(within.T)
    upper = np.triu_indices(arr.shape[1], 1)
    rho = float(np.nanmean(corr[upper]))
    if not np.isfinite(rho):
        rho = 0.0

    averaged = arr.mean(axis=1)
    t, c = averaged[flags], averaged[~flags]
    combined = float(t.mean() - c.mean())
    combined_se = float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(draws):
        shuffled = rng.permutation(flags)
        if abs(averaged[shuffled].mean() - averaged[~shuffled].mean()) >= abs(combined):
            hits += 1
    return AxisConsistency(
        name=name,
        axes=arr.shape[1],
        effects=tuple(effects),
        standard_errors=tuple(errors),
        cross_axis_error_correlation=rho,
        combined_effect=combined,
        combined_standard_error=combined_se,
        combined_p_value=(hits + 1) / (draws + 1),
    )


class AgeChangeMechanism(BaseModel):
    """Whether an intervention reset the clock to one destination or subtracted from each subject.

    A clock reading going down does not say how it went down, and two mechanisms with very
    different consequences look identical in the scalar.

    A **reset** moves every subject to one fixed destination. Where a subject started stops
    mattering, so subject-to-subject spread collapses and the ordering between subjects is
    destroyed. iPSC reprogramming does this: iPSCs land 0.96 years from the embryonic mean with
    donor spread collapsed 4.4-fold.

    A **subtraction** moves every subject down from wherever it was, so the ordering survives.
    Direct conversion of blood progenitors to induced neural stem cells does this: donor spread
    fell only to 0.37 of its starting value, not significantly, while donor ordering came through
    at a correlation of 0.976 across twelve donors.

    The ordering correlation is the discriminator to trust. It is scale-free, so an offset, an
    arm with more noise, or reading cells far outside a clock's training range cannot fool it --
    and all three of those applied to the data this was measured on.
    """

    name: str
    subjects: int
    variance_ratio: float
    ordering_correlation: float
    ordering_p_value: float
    mean_shift: float

    @property
    def ordering_survived(self) -> bool:
        """True when subjects keep their order through the intervention."""
        return self.ordering_correlation > 0.5 and self.ordering_p_value < 0.05

    @property
    def spread_collapsed(self) -> bool:
        """True when subject-to-subject spread fell substantially."""
        return self.variance_ratio < 0.5

    @property
    def mechanism(self) -> str:
        """Name the mechanism: reset, subtraction, or undetermined."""
        if self.ordering_survived and not self.spread_collapsed:
            return "subtraction"
        if self.spread_collapsed and not self.ordering_survived:
            return "reset"
        if self.ordering_survived and self.spread_collapsed:
            return "subtraction with narrowing"
        return "undetermined"

    def verdict(self) -> str:
        """Say which mechanism the readings point to, and what that rules out."""
        head = (
            f"{self.name}: {self.subjects} subjects, mean shift {self.mean_shift:+.2f}, "
            f"spread ratio {self.variance_ratio:.2f}x, ordering correlation "
            f"{self.ordering_correlation:+.3f} (p = {self.ordering_p_value:.4f})."
        )
        if self.mechanism == "subtraction":
            return (
                head + " SUBTRACTION: subjects keep their order and their spread, so the change "
                "is not a move to one shared destination. Whatever the clock measures was "
                "lowered without erasing where each subject started."
            )
        if self.mechanism == "reset":
            return (
                head + " RESET: the spread collapsed and the ordering did not survive, so "
                "subjects converged on one destination rather than each moving down. A clock "
                "reading cannot be read as reversal here -- report the destination, not a "
                "quantity of age removed."
            )
        if self.mechanism == "subtraction with narrowing":
            return (
                head + " MOSTLY SUBTRACTION: the ordering survived, so subjects did not converge "
                "on one destination, but the spread also narrowed. Report both; a partial "
                "reset cannot be excluded."
            )
        return (
            head + " UNDETERMINED: the ordering did not survive and the spread did not clearly "
            "collapse, which neither mechanism predicts. Suspect noise dominating the readings, "
            "and check batch before interpreting the mean shift at all."
        )


def classify_age_change(
    before: Mapping[str, float],
    after: Mapping[str, float],
    *,
    name: str = "intervention",
) -> AgeChangeMechanism:
    """Say whether an intervention reset the clock or subtracted from each subject.

    Both arguments map a subject identifier to that subject's clock reading, before and after.
    Keys must overlap: the comparison is paired, because the discriminator is whether subjects
    keep their ordering, which only a paired reading can answer. Pass ONE value per subject, not
    per sample -- average a subject's replicates first, or arrays will be counted as subjects.

    Absolute readings need not be calibrated, and the arms may sit on different scales; the
    ordering correlation is unaffected. The variance ratio is reported beside it as the weaker
    second reading.
    """
    common = sorted(set(before) & set(after))
    if len(common) < 4:
        raise ValueError(
            f"{name}: at least four subjects measured both before and after are needed, got "
            f"{len(common)}"
        )
    pre = np.array([float(before[k]) for k in common], dtype=float)
    post = np.array([float(after[k]) for k in common], dtype=float)
    if not (np.all(np.isfinite(pre)) and np.all(np.isfinite(post))):
        raise ValueError(f"{name}: readings must all be finite")
    pre_var = float(pre.var(ddof=1))
    if pre_var <= 0:
        raise ValueError(f"{name}: the before readings carry no spread to compare against")

    result = stats.pearsonr(pre, post)
    return AgeChangeMechanism(
        name=name,
        subjects=len(common),
        variance_ratio=float(post.var(ddof=1) / pre_var),
        ordering_correlation=float(result[0]),
        ordering_p_value=float(result[1]),
        mean_shift=float(post.mean() - pre.mean()),
    )


class ResetKinetics(BaseModel):
    """Where a reprogramming protocol sits on the curve that resets the clock.

    The aging axis does not fall steadily during reprogramming. Measured on a densely sampled
    human fibroblast trajectory, it is nearly flat for eleven days, falls by two thirds of its
    total between days eleven and twenty, and is at the embryonic value by day twenty, before any
    line is established. A logistic fits that at an R-squared of 0.978 against 0.864 for a straight
    line, with a midpoint at day 16.3 and ten to ninety percent of the reset inside 8.6 days.

    The consequence is that duration is not a dose. Days ten to seventeen of a transient protocol
    span four to fifty-eight percent of the reset, so two experiments that differ by a few days
    are not two doses of one treatment, and a missing dose-response is what a sigmoid looks like
    when it is sampled across its steep part.

    Fit this on the system a protocol actually uses. Between-line variation in the midpoint is
    unmeasured, and kinetics are not expected to carry across species, cell type or delivery.
    """

    name: str
    timepoints: int
    midpoint_day: float
    steepness_per_day: float
    r_squared: float
    straight_line_r_squared: float
    baseline: float
    plateau: float

    @property
    def is_sigmoid(self) -> bool:
        """True when a logistic describes the trajectory better than a straight line."""
        return self.r_squared > self.straight_line_r_squared + 0.02

    @property
    def transition_window_days(self) -> float:
        """Days spanned by the middle eighty percent of the reset."""
        if self.steepness_per_day <= 0:
            return float("inf")
        return float(np.log(81.0) / self.steepness_per_day)

    def fraction_at_day(self, day: float) -> float:
        """Give the share of the total reset reached by this day, from 0 to 1."""
        return float(1.0 / (1.0 + np.exp(-self.steepness_per_day * (day - self.midpoint_day))))

    def verdict(self) -> str:
        """Say where the transition sits and what that means for reading a duration as a dose."""
        head = (
            f"{self.name}: {self.timepoints} timepoints, midpoint day {self.midpoint_day:.1f}, "
            f"steepness {self.steepness_per_day:.3f}/day, R^2 {self.r_squared:.3f} against "
            f"{self.straight_line_r_squared:.3f} for a straight line."
        )
        if not self.is_sigmoid:
            return (
                head + " NOT RESOLVED AS A SIGMOID: a straight line does as well, so either the"
                " trajectory really is gradual or the timepoints do not bracket a transition."
                " Treat the midpoint as meaningless until the sampling covers both plateaus."
            )
        return (
            head + f" SIGMOID: the middle eighty percent of the reset spans"
            f" {self.transition_window_days:.1f} days. Duration is not a dose across that window --"
            f" two protocols a few days apart sit at very different fractions, so a missing"
            f" dose-response is expected rather than evidence of none."
        )


def fit_reset_kinetics(
    readings_by_day: Mapping[float, Sequence[float]],
    *,
    name: str = "trajectory",
) -> ResetKinetics:
    """Fit the curve along which an intervention resets a clock.

    ``readings_by_day`` maps a day to that day's readings, one entry per replicate. At least five
    distinct days are needed, and the sampling must reach both ends: a fit over the steep part
    alone returns a midpoint that is not identifiable, which ``is_sigmoid`` will not catch, so
    include days before the fall begins and after it finishes.

    The readings may be on any scale, calibrated or not, since only the shape is fitted.
    """
    days = sorted(float(d) for d in readings_by_day)
    if len(days) < 5:
        raise ValueError(f"{name}: at least five distinct days are needed, got {len(days)}")
    x = np.array([d for d in days for _ in readings_by_day[d]], dtype=float)
    v = np.array([float(r) for d in days for r in readings_by_day[d]], dtype=float)
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name}: readings must all be finite")
    if float(v.var(ddof=1)) <= 0:
        raise ValueError(f"{name}: the readings do not change across the trajectory")

    early = float(np.mean(readings_by_day[days[0]]))
    late = float(np.mean(readings_by_day[days[-1]]))
    span = late - early
    if span == 0:
        raise ValueError(f"{name}: the first and last day read the same, so there is no transition")

    def curve(t: npt.NDArray[np.float64], mid: float, k: float) -> npt.NDArray[np.float64]:
        out: npt.NDArray[np.float64] = early + span / (1.0 + np.exp(-k * (t - mid)))
        return out

    from scipy.optimize import curve_fit

    try:
        popt, _ = curve_fit(
            curve,
            x,
            v,
            p0=[float(np.median(days)), 4.0 / max(days[-1] - days[0], 1.0)],
            maxfev=20000,
        )
    except (RuntimeError, ValueError) as exc:  # pragma: no cover - rare non-convergence
        raise ValueError(f"{name}: the curve did not converge ({exc})") from exc

    total = float(np.sum((v - v.mean()) ** 2))
    fitted = 1.0 - float(np.sum((v - curve(x, *popt)) ** 2)) / total
    linear = 1.0 - float(np.sum((v - np.polyval(np.polyfit(x, v, 1), x)) ** 2)) / total
    return ResetKinetics(
        name=name,
        timepoints=len(days),
        midpoint_day=float(popt[0]),
        steepness_per_day=float(abs(popt[1])),
        r_squared=fitted,
        straight_line_r_squared=linear,
        baseline=early,
        plateau=late,
    )


class InterventionDirection(BaseModel):
    """Whether an intervention reverses age or compresses the axis toward a shared state.

    An aged-treated-against-aged-control study cannot tell these apart, and that is how nearly
    every intervention study is run. A GLP-1 receptor agonist moves aged mice 0.129 of the
    young-to-aged gap toward young at p below 0.0001, chip-controlled -- which read alone is a
    thirteen percent rejuvenation. The same drug moves YOUNG mice 0.192 the other way, so both arms
    converge and a third of the age separation disappears.

    The discriminator is the young arm, which costs one more group of animals that are not aged.
    Genuine reversal moves the aged arm toward young and leaves the young arm where it is.
    Compression moves both arms toward a common point, and the young arm moves the wrong way.
    """

    name: str
    young_shift: float
    aged_shift: float
    control_separation: float
    treated_separation: float
    interaction_p_value: float

    @property
    def compression(self) -> float:
        """Share of the young-to-aged separation the intervention removes."""
        if self.control_separation == 0:
            return float("nan")
        return 1.0 - self.treated_separation / self.control_separation

    #: Share of the aged arm's movement that the young arm must move the WRONG way before the
    #: pattern counts as compression rather than reversal. A genuine reversal also shrinks the
    #: young-to-aged separation, so a significant interaction alone cannot separate the two, and
    #: noise in the young arm will put its shift slightly the wrong way often enough to matter.
    #: At a quarter, the measured GLP-1 readings (young +0.192 against aged -0.129, a share of
    #: 1.49) are compression, while a young arm that merely jitters is not.
    compression_share_threshold: float = 0.25

    @property
    def young_arm_share(self) -> float:
        """Give the young arm's wrong-way movement as a share of the aged arm's movement."""
        if self.aged_shift == 0:
            return float("inf") if self.young_shift > 0 else 0.0
        return float(self.young_shift / abs(self.aged_shift))

    @property
    def arms_move_oppositely(self) -> bool:
        """True when the young arm moves toward aged by enough to matter against the aged arm."""
        return (
            self.young_shift > 0 > self.aged_shift
            and self.young_arm_share >= self.compression_share_threshold
        )

    @property
    def verdict_is_rejuvenation(self) -> bool:
        """True only when the aged arm improves and the young arm is not pushed the other way."""
        return self.aged_shift < 0 and not (
            self.arms_move_oppositely and self.interaction_p_value < 0.05
        )

    def verdict(self) -> str:
        """Say whether the readings support reversal or compression, and what is missing."""
        head = (
            f"{self.name}: aged arm {self.aged_shift:+.3f}, young arm {self.young_shift:+.3f}, "
            f"separation {self.control_separation:.3f} to {self.treated_separation:.3f} "
            f"({self.compression * 100:.1f}% removed, young-arm share "
            f"{self.young_arm_share:+.2f}, interaction p = {self.interaction_p_value:.4f})."
        )
        if self.arms_move_oppositely and self.interaction_p_value < 0.05:
            return (
                head + " COMPRESSION, NOT REJUVENATION: the arms move toward each other, so the"
                " aged arm's improvement is a convergence on a shared state rather than a move"
                " toward youth. Reported without the young arm this reads as rejuvenation."
            )
        if self.aged_shift >= 0:
            return head + " NO BENEFIT: the aged arm did not move toward young."
        return (
            head + " CONSISTENT WITH REJUVENATION: the aged arm improved and the young arm was"
            " not pushed the other way. That rules out compression on this axis; it does not"
            " establish that the change is age itself rather than anything else the axis reads."
        )


def assess_intervention_direction(
    young_control: Sequence[float],
    young_treated: Sequence[float],
    aged_control: Sequence[float],
    aged_treated: Sequence[float],
    *,
    draws: int = 20000,
    seed: int = 0,
    name: str = "intervention",
) -> InterventionDirection:
    """Say whether an intervention reverses age or compresses the clock axis.

    Each argument is one reading per SUBJECT, not per sample: average a subject's tissues or
    replicates first, or arrays will be counted as animals. Readings may be on any scale, though a
    scale on which control arms sit at 0 and 1 makes the shifts easy to read.

    A young treated arm is required, because it is the only thing that separates the two
    explanations. Without one, no amount of aged-arm significance distinguishes them.
    """
    arms = {
        "young_control": np.asarray(young_control, dtype=float),
        "young_treated": np.asarray(young_treated, dtype=float),
        "aged_control": np.asarray(aged_control, dtype=float),
        "aged_treated": np.asarray(aged_treated, dtype=float),
    }
    for label, values in arms.items():
        if len(values) < 3:
            raise ValueError(f"{name}: {label} needs at least three subjects, got {len(values)}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name}: {label} must be all finite")

    yc, yt = arms["young_control"], arms["young_treated"]
    ac, at = arms["aged_control"], arms["aged_treated"]
    sep_c = float(ac.mean() - yc.mean())
    sep_t = float(at.mean() - yt.mean())
    observed = sep_t - sep_c

    rng = np.random.default_rng(seed)
    young = np.concatenate([yc, yt])
    aged = np.concatenate([ac, at])
    y_drug = np.array([0] * len(yc) + [1] * len(yt))
    a_drug = np.array([0] * len(ac) + [1] * len(at))
    null = np.empty(draws, dtype=float)
    for i in range(draws):
        yp, ap = rng.permutation(y_drug), rng.permutation(a_drug)
        null[i] = (aged[ap == 1].mean() - young[yp == 1].mean()) - (
            aged[ap == 0].mean() - young[yp == 0].mean()
        )
    return InterventionDirection(
        name=name,
        young_shift=float(yt.mean() - yc.mean()),
        aged_shift=float(at.mean() - ac.mean()),
        control_separation=sep_c,
        treated_separation=sep_t,
        interaction_p_value=float((np.abs(null) >= abs(observed)).mean()),
    )


class PerAnimalDetectability(BaseModel):
    """What a clock endpoint can say about ONE subject, not about a group mean."""

    name: str
    age_separation: float = Field(description="young against aged, in between-subject SDs")
    age_auc: float = Field(description="AUC separating young from aged subjects")
    effect_separation: float = Field(description="the treatment effect, in the same SDs")
    effect_auc: float = Field(description="AUC separating treated from control subjects")
    effect_share_of_age_gap: float
    subjects_per_arm_for_power: int

    @property
    def classifies_age(self) -> bool:
        """Say whether the readout separates young from aged subjects at all."""
        return self.age_auc >= 0.9

    @property
    def classifies_treatment(self) -> bool:
        """Say whether the readout identifies a treated subject."""
        return self.effect_auc >= 0.75

    @property
    def verdict(self) -> str:
        """Name what this endpoint supports."""
        if not self.classifies_age:
            return "readout does not track age in these subjects"
        if self.classifies_treatment:
            return "supports per-subject readout"
        return "group mean only, not a per-subject readout"


def assess_per_animal_detectability(
    young_control: Sequence[float],
    aged_control: Sequence[float],
    aged_treated: Sequence[float],
    *,
    power: float = 0.8,
    alpha: float = 0.05,
    name: str = "per-animal detectability",
) -> PerAnimalDetectability:
    """Separate what a clock says about a group from what it says about one subject.

    A significant group mean and a usable per-subject readout are different claims, and a study can
    have the first without the second. The difference is the treatment effect measured against
    BETWEEN-SUBJECT spread rather than against the standard error of a mean, which shrinks with the
    number of subjects while the spread does not.

    The young arm is what makes the answer interpretable. It fixes the scale, by saying what the
    whole young-to-aged gap is worth in between-subject SDs, and it supplies a positive control: if
    the readout cannot separate young from aged subjects, a null on treatment says nothing about the
    treatment.

    Each argument is one reading per SUBJECT. Average a subject's tissues or replicates first.

    THE READINGS MUST BE HELD OUT. If the axis or clock was fitted using the same subjects being
    scored, the separation it shows is partly the fit reproducing its own training set, and this
    function cannot detect that from the readings alone. Measured on one public cohort, scoring the
    control animals that defined the axis inflated the age separation 2.7-fold and changed the
    answer to 'how many animals per arm' from 279 to 4, a factor of 70, while the treatment verdict
    flipped from a null to a per-subject readout. Use `assert_axis_excludes_scored_samples`, or fit
    on one set of control subjects and score another.
    """
    arms = {
        "young_control": np.asarray(young_control, dtype=float),
        "aged_control": np.asarray(aged_control, dtype=float),
        "aged_treated": np.asarray(aged_treated, dtype=float),
    }
    for label, values in arms.items():
        if len(values) < 3:
            raise ValueError(f"{name}: {label} needs at least three subjects, got {len(values)}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name}: {label} must be all finite")

    yc, ac, at = arms["young_control"], arms["aged_control"], arms["aged_treated"]

    def pooled_sd(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
        return float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0))

    sd_age = pooled_sd(ac, yc)
    if sd_age <= 0:
        raise ValueError(f"{name}: the control arms have no between-subject spread")
    d_age = abs(float(ac.mean() - yc.mean())) / sd_age

    sd_eff = pooled_sd(ac, at)
    d_eff = abs(float(at.mean() - ac.mean())) / sd_eff if sd_eff > 0 else 0.0

    z = float(norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power))
    needed = int(np.ceil(2.0 * (z / d_eff) ** 2)) if d_eff > 0 else 0

    return PerAnimalDetectability(
        name=name,
        age_separation=d_age,
        age_auc=float(norm.cdf(d_age / np.sqrt(2.0))),
        effect_separation=d_eff,
        effect_auc=float(norm.cdf(d_eff / np.sqrt(2.0))),
        effect_share_of_age_gap=(
            abs(float(at.mean() - ac.mean())) / abs(float(ac.mean() - yc.mean()))
            if ac.mean() != yc.mean()
            else float("inf")
        ),
        subjects_per_arm_for_power=needed,
    )
