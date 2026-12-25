"""Liver and Heart formulas: one chew a week for six months, on JustFoodForDogs."""
from rejuvenatekit.synergy import oncorisk as o

DOG_KG = 15.65
FOOD_G_DM = 20.0
IU2MG = o.VITAMIN_E_IU_TO_ALPHA_TE_MG
# JustFoodForDogs vitamin E, IU/kg dry matter, from their veterinary product guide.
JFFD = {"Fish & Sweet Potato": 80, "Venison & Squash": 115, "Digestive Care Low Fat": 146,
        "Turkey & Macaroni": 154, "Beef & Russet Potato": 223, "Chicken & Rice": 343,
        "Lamb & Brown Rice": 386, "JustFresh Beef": 512}
# Methionine+cystine, % of dry matter, where printed.
MET_CYS_PCT = {"Chicken & Rice": 1.11, "Lamb & Brown Rice": 1.55, "JustFresh Beef": 1.73,
               "Beef & Russet Potato": 1.145, "Fish & Sweet Potato": 1.698}

print("What JustFoodForDogs supplies, per kg of dog per day (SELECT's dose = 2.09 mg aTE/kg):")
for k, v in sorted(JFFD.items(), key=lambda x: x[1]):
    print(f"  {k:24s} {v:4d} IU/kg DM -> {v*FOOD_G_DM/1000*IU2MG:5.2f} mg aTE/kg/day")
print()

cys_chew = o.cysteine_equivalents_mg(n_acetylcysteine_mg=100.0, methionine_mg=100.0,
                                     glutathione_mg=50.0)
ve_liver = 30.0 / 7.0 / DOG_KG * IU2MG
ve_heart = 70.0 / 7.0 / DOG_KG * IU2MG
cys_day = cys_chew / 7.0 / DOG_KG
print(f"One chew a week adds: liver {ve_liver:.3f}, heart {ve_heart:.3f} mg aTE/kg/day;")
print(f"  liver sulfur amino acids {cys_day:.2f} mg cysteine-eq/kg/day\n")

d = o.DogProfile(weight_kg=DOG_KG, age_years=10.0)
dr_ve, dr_nac = o.DOSE_RESPONSES["031-vitamin-e"], o.DOSE_RESPONSES["022-n-acetylcysteine"]
ag = o.load_onco_knowledge()["agents"]
base, _ = o.lifetime_cancer_risk(d, start_age_years=10.0)
print(f"{DOG_KG} kg dog, baseline lifetime cancer death {100*base:.1f}%")
print(f"{'recipe':24s} {'liver 6mo':>10s} {'heart 6mo':>10s} {'liver lifelong':>15s}")

for recipe, iu in sorted(JFFD.items(), key=lambda x: x[1]):
    diet_ve = iu * FOOD_G_DM / 1000 * IU2MG
    pct = MET_CYS_PCT.get(recipe, 1.3)
    diet_nac = o.nac_equivalent_mg(pct / 100 * FOOD_G_DM * 1000 * 0.30)
    out = []
    for product, ve in (("liver", ve_liver), ("heart", ve_heart)):
        k_ve = dr_ve.scale(diet_ve + ve) - dr_ve.scale(diet_ve)
        eff = {c: k_ve * ag["031-vitamin-e"]["channels"].get(c, 0.0) for c in o.CHANNELS}
        if product == "liver":
            k_nac = dr_nac.scale(diet_nac + o.nac_equivalent_mg(cys_day)) - dr_nac.scale(diet_nac)
            for c in o.CHANNELS:
                eff[c] += k_nac * ag["022-n-acetylcysteine"]["channels"].get(c, 0.0)
                eff[c] += (1 / 7) * ag["057-curcumin-alone"]["channels"].get(c, 0.0)
        else:
            for c in o.CHANNELS:
                eff[c] += (1 / 7) * ag["059-quercetin"]["channels"].get(c, 0.0)
        for window in ((10.0, 10.5), (10.0, None)):
            p, _ = o.lifetime_cancer_risk(d, effects=eff, start_age_years=window[0],
                                         until_age_years=window[1])
            out.append(100 * (p - base) / base)
    print(f"  {recipe:24s} {out[0]:+9.3f}% {out[2]:+9.3f}% {out[1]:+14.3f}%")
