"""Score rapamycin against canine lymphoma on its own, and look for where it would flip.

The all-tumour model cannot answer the question an owner asks about an immunosuppressant.
This runs the lymphoid component over every dosing schedule and over the parameters that
could change the sign, so the answer comes with its own sensitivity rather than as a point.
"""

from __future__ import annotations

from rejuvenatekit.synergy import oncorisk as o

DOG = o.DogProfile(weight_kg=30.0, age_years=10.0)
MTOR_PROMOTION = o.calibrate_mtor_promotion()
SCHEDULES = (
    ("weekly", 168.0),
    ("every 5 days", 120.0),
    ("every 3 days", 72.0),
    ("every other day", 48.0),
    ("daily", 24.0),
)
SUBTYPE_MIXES = (
    ("all breeds", None),
    ("boxer, T-cell heavy", {"b_cell": 0.25, "t_cell_high_grade": 0.60, "t_zone": 0.15}),
    ("rottweiler, B-cell", {"b_cell": 0.95, "t_cell_high_grade": 0.03, "t_zone": 0.02}),
)


def score(
    interval_h: float,
    scenario: str = "enteric_patent",
    tumour: o.TumourType | None = None,
    multiplier: float = 1.0,
) -> tuple[float, o.ExposureProfile]:
    """Relative change in lymphoma death for one schedule, PK scenario and exposure."""
    exposure = o.rapamycin_exposure(scenario, interval_h=interval_h, exposure_multiplier=multiplier)
    effect = o.AgentOncoEffect(
        agent_id="142-rapamycin",
        promotion=MTOR_PROMOTION * exposure.mtorc1_engagement,
        clearance=0.05 * exposure.mtorc1_engagement,
    )
    baseline, treated, _channels = o.lymphoma_risk(
        DOG, effect, exposure=exposure, immune_channel=True, tumour=tumour
    )
    return 100.0 * (treated - baseline) / baseline, exposure


def main() -> None:
    """Print the schedule table, the sensitivity sweep and the flip search."""
    print("LYMPHOMA, by dosing interval (30 kg dog from age 10)")
    print(f"{'schedule':16s} {'PK':12s} {'engage':>7s} {'suppress':>9s} {'lymphoma':>9s}")
    for name, interval in SCHEDULES:
        for scenario in ("enteric_patent", "immediate_release"):
            relative, exposure = score(interval, scenario)
            print(
                f"{name:16s} {scenario[:11]:12s} {exposure.mtorc1_engagement:7.3f} "
                f"{exposure.lymphocyte_suppression:9.3f} {relative:+8.1f}%"
            )

    print("\nSENSITIVITY on the softest parameters, weekly, enteric PK")
    for ebv in (0.48, 0.67, 0.90):
        tumour = o.canine_lymphoma_type(ebv_positive_fraction=ebv)
        relative, _ = score(168.0, tumour=tumour)
        print(
            f"  EBV-positive share of PTLD {ebv:.2f} "
            f"(transferable {1 - ebv:.2f}): {relative:+6.2f}%"
        )
    for label, shares in SUBTYPE_MIXES:
        tumour = o.canine_lymphoma_type(subtype_shares=shares)
        relative, _ = score(168.0, tumour=tumour)
        print(
            f"  subtype mix {label:22s} "
            f"(promotion x{tumour.promotion_multiplier:.2f}): {relative:+6.2f}%"
        )
    for weight in (1.0, 2.0, 4.0):
        tumour = o.canine_lymphoma_type(immune_multiplier=weight)
        relative, _ = score(168.0, tumour=tumour)
        print(f"  lymphoid immune weight x{weight:.1f}: {relative:+6.2f}%")

    print("\nWHERE IT FLIPS: exposure multiplier needed to make weekly dosing harmful")
    for scenario in ("enteric_patent", "immediate_release"):
        flipped = None
        for multiplier in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
            relative, _ = score(168.0, scenario, multiplier=float(multiplier))
            if relative > 0:
                flipped = multiplier
                break
        verdict = f"x{flipped}" if flipped else "never, up to x64"
        print(f"  {scenario:18s}: {verdict}")


if __name__ == "__main__":
    main()
