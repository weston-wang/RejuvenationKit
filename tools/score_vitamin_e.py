"""Vitamin E: what the recipe choice is worth, and what the chews add on top of it.

Calibrated to SELECT's all-cancer hazard ratio of 1.07 rather than its prostate-only 1.17,
with the 99% interval carried as the band.
"""

from rejuvenatekit.synergy import oncorisk as o

KG = 15.65
PUFA = 1.5 / KG
FOOD_G_DM = 20.0
IU2MG = o.VITAMIN_E_IU_TO_ALPHA_TE_MG
d = o.DogProfile(weight_kg=KG, age_years=10.0)
base, _ = o.lifetime_cancer_risk(d, start_age_years=10.0)
req = o.dog_vitamin_e_requirement(KG, pufa_g_per_kg_day=PUFA)

RECIPES = {
    "Fish & Sweet Potato": 80,
    "Venison & Squash": 115,
    "Turkey & Macaroni": 154,
    "Beef & Russet Potato": 223,
    "Chicken & Rice": 343,
    "Lamb & Brown Rice": 386,
    "JustFresh Beef": 512,
}
print("RECIPE CHOICE: each recipe against the lowest-vitamin-E one, 15.65 kg dog from age 10")
lowest = min(RECIPES.values()) * FOOD_G_DM / 1000 * IU2MG
ref = {}
for hr in (1.07, 1.19):
    ch = o.vitamin_e_channels(lowest, weight_kg=KG, pufa_g_per_kg_day=PUFA, target_hr=hr)
    p, _ = o.lifetime_cancer_risk(d, effects=ch, start_age_years=10.0)
    ref[hr] = p
print(f"{'recipe':24s} {'mg aTE/kg/d':>12s} {'x req':>6s} {'central':>9s} {'worst':>8s}")
for name, iu in sorted(RECIPES.items(), key=lambda x: x[1]):
    dose = iu * FOOD_G_DM / 1000 * IU2MG
    cells = []
    for hr in (1.07, 1.19):
        ch = o.vitamin_e_channels(dose, weight_kg=KG, pufa_g_per_kg_day=PUFA, target_hr=hr)
        p, _ = o.lifetime_cancer_risk(d, effects=ch, start_age_years=10.0)
        cells.append(100 * (p - ref[hr]) / ref[hr])
    print(f"  {name:24s} {dose:12.2f} {dose / req:6.1f} {cells[0]:+8.2f}% {cells[1]:+7.2f}%")

print("\nCHEWS on top of Wes's rotation (2.11 mg aTE/kg/day), both chews together")
diet = 2.11
ag = o.load_onco_knowledge()["agents"]
for label, per_week in (("once a week", 1.0), ("every other day", 3.5), ("daily", 7.0)):
    add = (30.0 + 70.0) * per_week / 7.0 / KG * IU2MG
    cells = []
    for hr in (1.07, 1.19):
        a = o.vitamin_e_channels(diet, weight_kg=KG, pufa_g_per_kg_day=PUFA, target_hr=hr)
        b = o.vitamin_e_channels(diet + add, weight_kg=KG, pufa_g_per_kg_day=PUFA, target_hr=hr)
        eff = {c: b[c] - a[c] for c in o.CHANNELS}
        for until in (10.5, None):
            p, _ = o.lifetime_cancer_risk(
                d, effects=eff, start_age_years=10.0, until_age_years=until
            )
            cells.append(100 * (p - base) / base)
    print(
        f"  {label:16s} adds {add:.3f} mg/kg/d  6 months {cells[0]:+.3f}% to {cells[2]:+.3f}%"
        f"   lifelong {cells[1]:+.3f}% to {cells[3]:+.3f}%"
    )
