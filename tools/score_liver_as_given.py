"""Score the ThorneVet Liver Support chew as actually given: 1 chew once or twice a week
to a 32-37 lb dog, as an increment over what ordinary dog food already supplies."""

from rejuvenatekit.synergy.oncorisk import (
    CHANNELS,
    DogProfile,
    DOSE_RESPONSES,
    VITAMIN_E_IU_TO_ALPHA_TE_MG as IU2MG,
    cysteine_equivalents_mg,
    lifetime_cancer_risk,
    load_onco_knowledge,
    nac_equivalent_mg,
)

ag = load_onco_knowledge()["agents"]

DOG_KG = (32 + 37) / 2 * 0.4536  # 15.65 kg, the dogs actually dosed
FOOD_G_DM_PER_KG_BW_DAY = 20.0  # the project's standing conversion

# --- what the diet already supplies -------------------------------------------------
# Vitamin E: AAFCO adult minimum 50 IU/kg DM; commercial foods typically run 150-250 IU/kg
# DM because tocopherols double as the preservative. Range carried, not a point value.
FOOD_VIT_E_IU_PER_KG_DM = (50.0, 150.0, 250.0)
# Methionine + cystine: AAFCO adult minimum 0.65% of DM.
FOOD_MET_CYS_PCT_DM = 0.65

print(f"Dogs dosed: {DOG_KG:.2f} kg (32-37 lb). Label is 1 chew per 11.34 kg, so a chew is")
print(f"{11.34 / DOG_KG:.2f} of the label dose per kg on a dosing day.\n")

print("WHAT THE DIET ALREADY SUPPLIES, per kg body weight per day")
for iu in FOOD_VIT_E_IU_PER_KG_DM:
    per_kg_bw = iu * FOOD_G_DM_PER_KG_BW_DAY / 1000.0
    print(
        f"  vitamin E at {iu:5.0f} IU/kg DM -> {per_kg_bw:5.2f} IU/kg/day = "
        f"{per_kg_bw * IU2MG:5.3f} mg alpha-TE/kg/day"
    )
met_cys = FOOD_MET_CYS_PCT_DM / 100.0 * FOOD_G_DM_PER_KG_BW_DAY * 1000.0
print(f"  methionine+cystine at {FOOD_MET_CYS_PCT_DM}% DM -> {met_cys:.0f} mg/kg/day")
print(
    f"  (SELECT's per-kg dose, for scale: {DOSE_RESPONSES['031-vitamin-e'].anchor_dose_mg_per_kg_day:.2f} mg alpha-TE/kg/day)\n"
)

print("WHAT THE CHEW ADDS, averaged over a week")
cys_per_chew = cysteine_equivalents_mg(
    n_acetylcysteine_mg=100.0, methionine_mg=100.0, glutathione_mg=50.0
)
for label, per_week in (("twice a week", 2.0), ("once a week", 1.0)):
    ve_day = 30.0 * per_week / 7.0 / DOG_KG * IU2MG
    cys_day = cys_per_chew * per_week / 7.0 / DOG_KG
    print(
        f"  {label}: vitamin E {ve_day:.3f} mg alpha-TE/kg/day, "
        f"sulfur amino acids {cys_day:.2f} mg cysteine-eq/kg/day"
    )
    for iu in FOOD_VIT_E_IU_PER_KG_DM:
        diet = iu * FOOD_G_DM_PER_KG_BW_DAY / 1000.0 * IU2MG
        print(
            f"      vs {iu:5.0f} IU/kg DM food: +{100 * ve_day / diet:5.1f}% on dietary vitamin E"
        )
    print(
        f"      vs diet methionine+cystine:   +{100 * cys_day / met_cys:5.1f}% on dietary sulfur amino acids"
    )
print()

# --- score it as an increment -------------------------------------------------------
# The baseline is fitted to real canine cancer data from dogs eating ordinary food, so the
# food's own vitamin E is already inside the baseline. Only the increment is chargeable.
d = DogProfile(weight_kg=15.65, age_years=10.0)
base, _ = lifetime_cancer_risk(d, start_age_years=10.0)
print(f"15.65 kg dog from age 10, baseline lifetime cancer death {100 * base:.1f}%")
dr_ve = DOSE_RESPONSES["031-vitamin-e"]
dr_nac = DOSE_RESPONSES["022-n-acetylcysteine"]
for label, per_week in (("twice a week", 2.0), ("once a week", 1.0)):
    ve_day = 30.0 * per_week / 7.0 / DOG_KG * IU2MG
    cys_day = cys_per_chew * per_week / 7.0 / DOG_KG
    nac_day = nac_equivalent_mg(cys_day)
    for iu in (50.0, 150.0, 250.0):
        diet_ve = iu * FOOD_G_DM_PER_KG_BW_DAY / 1000.0 * IU2MG
        diet_nac = nac_equivalent_mg(met_cys * 0.30)  # the cysteine-yielding share
        # marginal effect: saturation at (diet+supplement) minus saturation at diet alone
        k_ve = dr_ve.scale(diet_ve + ve_day) - dr_ve.scale(diet_ve)
        k_nac = dr_nac.scale(diet_nac + nac_day) - dr_nac.scale(diet_nac)
        total = {c: 0.0 for c in CHANNELS}
        for c in CHANNELS:
            total[c] += k_ve * ag["031-vitamin-e"]["channels"].get(c, 0.0)
            total[c] += k_nac * ag["022-n-acetylcysteine"]["channels"].get(c, 0.0)
            total[c] += (per_week / 7.0) * ag["057-curcumin-alone"]["channels"].get(c, 0.0)
        t, _ = lifetime_cancer_risk(d, effects=total, start_age_years=10.0)
        print(
            f"  {label:12s}, food at {iu:5.0f} IU/kg DM: "
            f"vitE increment x{k_ve:+.4f}, cysteine increment x{k_nac:+.4f} "
            f"-> {100 * (t - base) / base:+6.2f}%"
        )
