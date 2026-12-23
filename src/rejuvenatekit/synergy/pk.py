"""Digital signal processing layer: dose schedules, exposure and effect bandwidth.

An oral regimen is a periodic impulse train. A one-compartment model with first-order
absorption and elimination is a linear time-invariant system, so steady-state exposure is
the train convolved with that system's impulse response. Rather than simulate the
convolution, this module evaluates the transfer function on the dosing harmonics, which
gives the exact steady state with no transient to discard:

    H(jw) = F * ka / ((ka + jw) * (ke + jw)),   c_n = H(j*w_n) / T,   w_n = 2*pi*n/T

Each mechanism node is then a one-pole low-pass filter with time constant ``tau`` (the lag
between a sustained exposure change and the node's new steady state), so the effect signal
at that node is the exposure spectrum multiplied by ``1 / (1 + j*w*tau)``.

Two consequences drive the synergy model:

* A node whose ``tau`` is long compared with the dosing interval sees only the mean
  exposure. For those nodes, dosing time of day and co-administration cannot matter.
* A node whose ``tau`` is short sees the ripple. There, a spiky exposure spends part of
  each cycle below the concentration that engages the node, and two agents interact only
  while both are above it.

The model is deliberately linear in concentration. Saturable absorption, enterohepatic
recirculation, autoinduction and tissue distribution are not represented, and canine
half-lives for most supplements are unmeasured; the priors in the knowledge file carry a
geometric standard deviation for that reason.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

HOURS_PER_DAY = 24.0

__all__ = [
    "ExposureSpectrum",
    "Regimen",
    "engagement_factor",
    "exposure_spectrum",
    "node_effect_signal",
    "temporal_overlap",
    "timescale_separation",
]


@dataclass(frozen=True)
class Regimen:
    """An oral regimen and the one-compartment parameters it feeds.

    Parameters
    ----------
    doses_per_day:
        Doses in 24 hours. Values below one are allowed and describe intermittent
        regimens, for example ``0.14`` for weekly rapamycin.
    half_life_h:
        Terminal elimination half-life in hours.
    absorption_half_life_h:
        Absorption half-life in hours.
    bioavailability:
        Oral bioavailability as a fraction. It scales exposure but not its shape.

    """

    doses_per_day: float
    half_life_h: float
    absorption_half_life_h: float
    bioavailability: float

    def __post_init__(self) -> None:  # noqa: D105
        if self.doses_per_day <= 0:
            raise ValueError("doses_per_day must be positive")
        if self.half_life_h <= 0 or self.absorption_half_life_h <= 0:
            raise ValueError("half-lives must be positive")
        if not 0.0 < self.bioavailability <= 1.0:
            raise ValueError("bioavailability must be in (0, 1]")

    @property
    def period_h(self) -> float:
        """Dosing interval in hours."""
        return HOURS_PER_DAY / self.doses_per_day


@dataclass(frozen=True)
class ExposureSpectrum:
    """Steady-state exposure of one regimen as Fourier coefficients.

    ``coefficients[0]`` is the mean and is normalised to 1, so the spectrum describes the
    shape of exposure, not its absolute size. ``period_h`` is the dosing interval.
    """

    coefficients: npt.NDArray[np.float64]
    period_h: float

    @property
    def harmonics(self) -> int:
        """Number of dosing harmonics retained."""
        return int(self.coefficients.size - 1)

    def signal(self, samples: int = 256) -> npt.NDArray[np.float64]:
        """Reconstruct one dosing period of the normalised exposure signal."""
        return _reconstruct(self.coefficients, samples)


def _reconstruct(coefficients: npt.NDArray[np.float64], samples: int) -> npt.NDArray[np.float64]:
    index = np.arange(1, coefficients.size)[:, None]
    phase = 2.0 * np.pi * index * np.arange(samples)[None, :] / samples
    harmonic_sum = 2.0 * np.real(coefficients[1:, None] * np.exp(1j * phase)).sum(axis=0)
    signal: npt.NDArray[np.float64] = np.real(coefficients[0]) + harmonic_sum
    return signal


def exposure_spectrum(regimen: Regimen, harmonics: int = 64) -> ExposureSpectrum:
    """Return the normalised steady-state exposure spectrum of ``regimen``."""
    if harmonics < 1:
        raise ValueError("harmonics must be at least 1")
    ke = np.log(2.0) / regimen.half_life_h
    ka = np.log(2.0) / regimen.absorption_half_life_h
    order = np.arange(harmonics + 1, dtype=float)
    omega = 2.0 * np.pi * order / regimen.period_h
    if abs(ka - ke) < 1e-9:  # critically damped case, avoid the removable singularity
        ka = ke * 1.001
    transfer = regimen.bioavailability * ka / ((ka + 1j * omega) * (ke + 1j * omega))
    coefficients = transfer / regimen.period_h
    mean = np.real(coefficients[0])
    if mean <= 0:
        raise ValueError("degenerate regimen: zero mean exposure")
    return ExposureSpectrum(coefficients=coefficients / mean, period_h=regimen.period_h)


def node_effect_signal(
    spectrum: ExposureSpectrum, tau_days: float, samples: int = 256
) -> npt.NDArray[np.float64]:
    """Normalised effect signal at a node with first-order lag ``tau_days``.

    The returned signal has mean 1 by construction; its ripple is the exposure ripple
    attenuated by the node's own low-pass response.
    """
    if tau_days < 0:
        raise ValueError("tau_days must be non-negative")
    tau_h = tau_days * HOURS_PER_DAY
    order = np.arange(spectrum.coefficients.size, dtype=float)
    omega = 2.0 * np.pi * order / spectrum.period_h
    filtered = spectrum.coefficients / (1.0 + 1j * omega * tau_h)
    # A regimen whose interval is long against its half-life approaches an impulse train,
    # and a truncated harmonic sum of one rings below zero (Gibbs). Concentrations cannot
    # be negative, so the reconstruction is clipped; the clipped area is small once the
    # node's own lag has attenuated the high harmonics.
    clipped: npt.NDArray[np.float64] = np.clip(_reconstruct(filtered, samples), 0.0, None)
    return clipped


def engagement_factor(signal: npt.NDArray[np.float64], half_saturation: float = 1.0) -> float:
    """Mean engagement of a saturable node driven by a fluctuating signal.

    The node responds as ``x / (x + half_saturation)``. Because that function is concave,
    a signal that spends part of each cycle near zero engages the node less than a flat
    signal of the same mean. The result is the time-averaged response divided by the
    response to a flat signal, so a flat signal returns 1 and a spiky one returns less.
    """
    clipped = np.clip(signal, 0.0, None)
    mean_response = float(np.mean(clipped / (clipped + half_saturation)))
    flat_response = 1.0 / (1.0 + half_saturation)
    return mean_response / flat_response


def temporal_overlap(
    first: npt.NDArray[np.float64], second: npt.NDArray[np.float64], phase_shift: int = 0
) -> float:
    """Overlap of two normalised effect signals over one common period.

    Both signals are scaled to a maximum of 1 and compared as ``sum(min) / sum(max)``,
    an intersection-over-union of the time each agent spends engaging its target. A
    ``phase_shift`` in samples offsets the second signal, which models two agents given at
    different times of day.
    """
    if first.size != second.size:
        raise ValueError("signals must share a sample count")
    shifted = np.roll(second, phase_shift)
    first_scaled = first / max(float(np.max(first)), 1e-12)
    second_scaled = shifted / max(float(np.max(shifted)), 1e-12)
    denominator = float(np.maximum(first_scaled, second_scaled).sum())
    if denominator <= 0:
        return 0.0
    return float(np.minimum(first_scaled, second_scaled).sum()) / denominator


def timescale_separation(first_taus: list[float], second_taus: list[float]) -> float:
    """How far apart two agents act in the time domain, in [0, 1].

    Each agent is summarised by the geometric mean of the response time constants of the
    nodes it acts on. The result is a squashed absolute difference in decades: 0 when both
    agents act on the same timescale and approaches 1 at three decades of separation.
    Separation is evidence of non-redundant coverage, not of benefit.
    """
    if not first_taus or not second_taus:
        return 0.0
    first_log = float(np.mean(np.log10(np.clip(first_taus, 1e-3, None))))
    second_log = float(np.mean(np.log10(np.clip(second_taus, 1e-3, None))))
    return float(np.tanh(abs(first_log - second_log) / 1.5))
