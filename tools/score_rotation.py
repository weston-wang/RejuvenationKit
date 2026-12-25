"""ThorneVet heart + liver chews against Wes's actual JustFoodForDogs rotation.

Dietary intake comes from maintenance energy, not from an assumed weight of food; the
earlier 20 g of dry matter per kg of body weight a day overstated it about 1.75-fold.
"""

from rejuvenatekit.synergy import oncorisk as o

DOG_KG = 15.65
IU2MG = o.VITAMIN_E_IU_TO_ALPHA_TE_MG
ag = o.load_onco_knowledge()["agents"]
dr_ve, dr_nac = o.DOSE_RESPONSES["031-vitamin-e"], o.DOSE_RESPONSES["022-n-acetylcysteine"]

# JustFoodForDogs, from their veterinary product guide: vitamin E IU/kg DM, met+cys % DM.
# vitamin E IU per 1000 kcal, met+cys % of dry matter.
RECIPES = {
    "Venison & Squash": (25, 1.543),
    "Chicken & Rice": (77, 1.11),
    "Fish & Sweet Potato": (17, 1.698),
    "Pork (JustFresh Home-Cooked)": (93, 1.76),
}
KCAL_DAY = o.DOG_MAINTENANCE_KCAL_PER_KG_075 * DOG_KG**0.75
FOOD_G_DM_DAY = KCAL_DAY / o.FRESH_FOOD_KCAL_PER_G_DRY_MATTER
FIRST = ["Venison & Squash", "Chicken & Rice", "Fish & Sweet Potato"]
SECOND = ["Venison & Squash", "Chicken & Rice", "Pork (JustFresh Home-Cooked)"]


def mean(names: list[str], idx: int) -> float:
    """Average one field of the rotated recipes."""
    return sum(RECIPES[n][idx] for n in names) / len(names)


print("Wes's rotation. Alpha-tocopherol has a 57 h half-life, so a rotation averages out")
print("rather than tracking each recipe.\n")
for label, names in (
    ("first ~3 months (venison/chicken/fish)", FIRST),
    ("last ~3 months (venison/chicken/pork)", SECOND),
):
    iu, pct = mean(names, 0), mean(names, 1)
    print(
        f"  {label:40s} {iu:5.1f} IU/1000 kcal -> "
        f"{o.diet_dose_mg_per_kg_day(weight_kg=DOG_KG, iu_per_1000_kcal=iu):.3f} mg aTE/kg/day, "
        f"met+cys {pct:.2f}% DM"
    )
iu_all = 0.5 * (mean(FIRST, 0) + mean(SECOND, 0))
pct_all = 0.5 * (mean(FIRST, 1) + mean(SECOND, 1))
print(
    f"  {'six-month average':40s} {iu_all:5.1f} IU/1000 kcal -> "
    f"{o.diet_dose_mg_per_kg_day(weight_kg=DOG_KG, iu_per_1000_kcal=iu_all):.3f} mg aTE/kg/day"
)
print("  (SELECT's per-kg dose for comparison: 2.09 mg aTE/kg/day)\n")

d = o.DogProfile(weight_kg=DOG_KG, age_years=10.0)
base, _ = o.lifetime_cancer_risk(d, start_age_years=10.0)
cys_chew = o.cysteine_equivalents_mg(
    n_acetylcysteine_mg=100.0, methionine_mg=100.0, glutathione_mg=50.0
)
print(f"{DOG_KG} kg dog from age 10, baseline lifetime cancer death {100 * base:.1f}%")
print("Both chews together. Range = no credit / full credit for the curcumin and quercetin.\n")
print(f"{'schedule':18s} {'per week':>9s} {'six months':>22s} {'lifelong':>22s}")

diet_ve = o.diet_dose_mg_per_kg_day(weight_kg=DOG_KG, iu_per_1000_kcal=iu_all)
diet_nac = o.nac_equivalent_mg(pct_all / 100 * FOOD_G_DM_DAY * 1000 / DOG_KG * 0.30)
for label, per_week in (("once a week", 1.0), ("every other day", 3.5), ("daily", 7.0)):
    ve = (30.0 + 70.0) * per_week / 7.0 / DOG_KG * IU2MG
    cys = cys_chew * per_week / 7.0 / DOG_KG
    k_ve = dr_ve.scale(diet_ve + ve) - dr_ve.scale(diet_ve)
    k_nac = dr_nac.scale(diet_nac + o.nac_equivalent_mg(cys)) - dr_nac.scale(diet_nac)
    cells = []
    for until in (10.5, None):
        vals = []
        for credit in (0.0, 1.0):
            eff = {
                c: k_ve * ag["031-vitamin-e"]["channels"].get(c, 0.0)
                + k_nac * ag["022-n-acetylcysteine"]["channels"].get(c, 0.0)
                + credit
                * (per_week / 7.0)
                * (
                    ag["057-curcumin-alone"]["channels"].get(c, 0.0)
                    + ag["059-quercetin"]["channels"].get(c, 0.0)
                )
                for c in o.CHANNELS
            }
            p, _ = o.lifetime_cancer_risk(
                d, effects=eff, start_age_years=10.0, until_age_years=until
            )
            vals.append(100 * (p - base) / base)
        cells.append(f"{max(vals):+.2f}% to {min(vals):+.2f}%")
    print(f"  {label:18s} {per_week:8.1f} {cells[0]:>22s} {cells[1]:>22s}")

print("\nVitamin E increment on the diet, which is what drives the positive end:")
for label, per_week in (("once a week", 1.0), ("every other day", 3.5), ("daily", 7.0)):
    ve = (30.0 + 70.0) * per_week / 7.0 / DOG_KG * IU2MG
    print(f"  {label:18s} adds {ve:.3f} mg aTE/kg/day = +{100 * ve / diet_ve:.0f}% on the food")
