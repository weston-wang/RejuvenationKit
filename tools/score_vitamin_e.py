"""Vitamin E: what the recipe choice is worth, and what the chews add on top of it.

Calibrated to SELECT's all-cancer hazard ratio of 1.07 rather than its prostate-only 1.17,
with the 99% interval carried as the band.

Dietary intake comes from maintenance energy, not from an assumed weight of food. The
earlier 20 g of dry matter per kg of body weight a day implied about 1.75 times a real
intake and inflated every dietary figure by that factor.
"""

from rejuvenatekit.synergy import oncorisk as o

KG = 15.65
PUFA = 1.5 / KG
IU2MG = o.VITAMIN_E_IU_TO_ALPHA_TE_MG
d = o.DogProfile(weight_kg=KG, age_years=10.0)
base, _ = o.lifetime_cancer_risk(d, start_age_years=10.0)
req = o.dog_vitamin_e_requirement(KG, pufa_g_per_kg_day=PUFA)

# IU per 1000 kcal where the label carries it, else per kg of dry matter.
RECIPES: dict[str, tuple[float, str]] = {
    "Fish & Sweet Potato": (17, "kcal"),
    "Venison & Squash": (25, "kcal"),
    "Beef & Russet Potato": (38, "kcal"),
    "Chicken & Rice": (77, "kcal"),
    "Lamb & Brown Rice": (78, "kcal"),
    "Pork (JustFresh)": (93, "kcal"),
    "Turkey & Macaroni": (154, "dm"),
    "JustFresh Beef": (512, "dm"),
}


def dose_of(recipe: str) -> float:
    """Give a recipe's alpha-tocopherol dose in mg/kg body weight/day."""
    value, basis = RECIPES[recipe]
    if basis == "kcal":
        return o.diet_dose_mg_per_kg_day(weight_kg=KG, iu_per_1000_kcal=value)
    return o.diet_dose_mg_per_kg_day(weight_kg=KG, iu_per_kg_dry_matter=value)


def main() -> None:
    """Print the recipe comparison and the chew increments over the owner's rotation."""
    print(f"Requirement {req:.3f} mg aTE/kg/day; maintenance {110 * KG**0.75:.0f} kcal/day")
    print("\nRECIPE CHOICE, each against the lowest, 15.65 kg dog from age 10")
    doses = {name: dose_of(name) for name in RECIPES}
    lowest = min(doses.values())
    ref = {}
    for hr in (1.07, 1.19):
        ch = o.vitamin_e_channels(lowest, weight_kg=KG, pufa_g_per_kg_day=PUFA, target_hr=hr)
        ref[hr], _ = o.lifetime_cancer_risk(d, effects=ch, start_age_years=10.0)
    print(f"{'recipe':24s} {'mg aTE/kg/d':>12s} {'x req':>6s} {'central':>9s} {'worst':>8s}")
    for name, dose in sorted(doses.items(), key=lambda x: x[1]):
        cells = []
        for hr in (1.07, 1.19):
            ch = o.vitamin_e_channels(dose, weight_kg=KG, pufa_g_per_kg_day=PUFA, target_hr=hr)
            p, _ = o.lifetime_cancer_risk(d, effects=ch, start_age_years=10.0)
            cells.append(100 * (p - ref[hr]) / ref[hr])
        print(f"  {name:24s} {dose:12.3f} {dose / req:6.1f} {cells[0]:+8.2f}% {cells[1]:+7.2f}%")

    first = ["Venison & Squash", "Chicken & Rice", "Fish & Sweet Potato"]
    second = ["Venison & Squash", "Chicken & Rice", "Pork (JustFresh)"]
    a = sum(doses[n] for n in first) / len(first)
    b = sum(doses[n] for n in second) / len(second)
    diet = (a + b) / 2
    print(f"\nWes's rotation: first half {a:.3f}, second half {b:.3f}, mean {diet:.3f} mg/kg/day")
    print(f"  = {diet / req:.1f}x the requirement (was reported as 2.11, i.e. 4.5x)")

    print("\nCHEWS on top of that rotation, both chews together")
    for label, per_week in (("once a week", 1.0), ("every other day", 3.5), ("daily", 7.0)):
        add = (30.0 + 70.0) * per_week / 7.0 / KG * IU2MG
        cells = []
        for hr in (1.07, 1.19):
            x = o.vitamin_e_channels(diet, weight_kg=KG, pufa_g_per_kg_day=PUFA, target_hr=hr)
            y = o.vitamin_e_channels(diet + add, weight_kg=KG, pufa_g_per_kg_day=PUFA, target_hr=hr)
            eff = {c: y[c] - x[c] for c in o.CHANNELS}
            for until in (10.5, None):
                p, _ = o.lifetime_cancer_risk(
                    d, effects=eff, start_age_years=10.0, until_age_years=until
                )
                cells.append(100 * (p - base) / base)
        print(
            f"  {label:16s} adds {add:.3f} mg/kg/d  6 months {cells[0]:+.3f}% to {cells[2]:+.3f}%"
            f"   lifelong {cells[1]:+.3f}% to {cells[3]:+.3f}%"
        )


if __name__ == "__main__":
    main()
