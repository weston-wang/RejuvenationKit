"""Plan a mouse lifespan study using real control lifespans from the ITP.

Resamples UM-HET3 control lifespans (NIA Interventions Testing Program cohort
C2011, by sex) and reports the simulated power of a restricted-mean-survival
comparison for several arm sizes and lifespan extensions. Replace the control
lifespans with your own colony's to plan your own study.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

from rejuvenatekit.datasets.itp import download_itp_lifespan, read_itp_lifespan
from rejuvenatekit.survival import simulate_lifespan_power


def main() -> None:
    """Print a power table for each sex."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=Path("data/itp"))
    parser.add_argument("--simulations", type=int, default=2000)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="openpyxl")
    frame = read_itp_lifespan(
        download_itp_lifespan("C2011", args.cache / "ITP_C2011_Lifespan.xlsx")
    )
    sizes = (10, 20, 40, 80, 120)
    for sex, label in (("f", "Female"), ("m", "Male")):
        controls = frame[(frame.group == "Control") & (frame.sex == sex) & frame.died]
        lifespans = controls.age_days.to_numpy()
        print(f"\n{label} UM-HET3 controls (n={len(lifespans)}), horizon 1050 days, alpha 0.05")
        print("extension  RMST gain   " + "  ".join(f"n={size:<4}" for size in sizes))
        for extension in (0.05, 0.10, 0.20):
            results = [
                simulate_lifespan_power(
                    lifespans,
                    animals_per_arm=size,
                    lifespan_extension=extension,
                    horizon=1050.0,
                    simulations=args.simulations,
                )
                for size in sizes
            ]
            powers = "  ".join(f"{result.power:6.2f}" for result in results)
            print(f"{extension:8.0%}  {results[0].expected_rmst_gain:6.0f} d   {powers}")


if __name__ == "__main__":
    main()
