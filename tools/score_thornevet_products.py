"""Score the three ThorneVet formulas at the label dose, daily and twice weekly.

Superseded for Wes's own dogs by tools/score_rotation.py, which scores what was actually
given against the food's own contribution. This one answers the simpler question of what
the products do at the dose on the tub.
"""

from rejuvenatekit.synergy.oncorisk import (
    CHANNELS,
    DOSE_RESPONSES,
    DogProfile,
    cysteine_equivalents_mg,
    lifetime_cancer_risk,
    load_onco_knowledge,
    nac_equivalent_mg,
    schedule_scale,
    selenium_scale,
)
from rejuvenatekit.synergy.oncorisk import (
    VITAMIN_E_IU_TO_ALPHA_TE_MG as IU2MG,
)

ag = load_onco_knowledge()["agents"]
KG = 11.34
SCHEDULES = {"daily": 24.0, "twice a week": 84.0}


def components(product):
    """Return [(label, agent_id, dose_scale, dose_mg_per_kg_day)]."""
    if product == "heart":
        ve = 70.0 / KG * IU2MG
        return [
            ("vitamin E 70 IU", "031-vitamin-e", DOSE_RESPONSES["031-vitamin-e"].scale(ve), ve),
            ("quercetin 50 mg", "059-quercetin", 1.0, 50.0 / KG),
        ]
    if product == "liver":
        cys = cysteine_equivalents_mg(
            n_acetylcysteine_mg=100.0, methionine_mg=100.0, glutathione_mg=50.0
        )
        nac = nac_equivalent_mg(cys) / KG
        ve = 30.0 / KG * IU2MG
        return [
            (
                "NAC + methionine + glutathione",
                "022-n-acetylcysteine",
                DOSE_RESPONSES["022-n-acetylcysteine"].scale(nac),
                nac,
            ),
            ("vitamin E 30 IU", "031-vitamin-e", DOSE_RESPONSES["031-vitamin-e"].scale(ve), ve),
            ("curcumin 50 mg", "057-curcumin-alone", 1.0, 50.0 / KG),
            ("selenium 20 mcg", "030-selenium", selenium_scale(20.0 / KG), 20.0 / KG),
        ]
    return [("curcumin 50 mg", "057-curcumin-alone", 1.0, 50.0 / KG)]


d = DogProfile(weight_kg=30.0, age_years=10.0)
base, _ = lifetime_cancer_risk(d, start_age_years=10.0)
print(f"30 kg dog from age 10, baseline lifetime cancer death {100 * base:.1f}%\n")

for product in ("joint", "heart", "liver"):
    print(f"=== ThorneVet {product.title()} ===")
    for sched, iv in SCHEDULES.items():
        if product == "joint" and sched != "daily":
            continue
        total = {c: 0.0 for c in CHANNELS}
        rows = []
        for label, aid, dscale, dose in components(product):
            ss = schedule_scale(
                aid, interval_h=iv, dose_response=DOSE_RESPONSES.get(aid), dose_mg_per_kg_day=dose
            )
            k = dscale * ss
            ch = ag[aid]["channels"]
            for c in CHANNELS:
                total[c] += k * ch.get(c, 0.0)
            solo = {c: k * ch.get(c, 0.0) for c in CHANNELS}
            t, _ = lifetime_cancer_risk(d, effects=solo, start_age_years=10.0)
            rows.append(
                f"      {label:32s} dose x{dscale:.2f}  sched x{ss:.2f}"
                f"  -> {100 * (t - base) / base:+6.2f}%"
            )
        t, _ = lifetime_cancer_risk(d, effects=total, start_age_years=10.0)
        print(
            f"  {sched}:  {100 * base:.1f}% -> {100 * t:.1f}%   "
            f"({100 * (t - base) / base:+.1f}% relative, {100 * (t - base):+.2f} points)"
        )
        for r in rows:
            print(r)
    print()
