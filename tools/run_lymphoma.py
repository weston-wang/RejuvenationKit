from rejuvenatekit.synergy import oncorisk as o
d = o.DogProfile(weight_kg=30.0, age_years=10.0)
mt = o.calibrate_mtor_promotion()

def score(interval_h, scen="enteric_patent", tumour=None, mult=1.0):
    ex = o.rapamycin_exposure(scen, interval_h=interval_h, exposure_multiplier=mult)
    eff = o.AgentOncoEffect(agent_id="142-rapamycin",
        promotion=mt*ex.mtorc1_engagement, clearance=0.05*ex.mtorc1_engagement)
    b, t, ch = o.lymphoma_risk(d, eff, exposure=ex, immune_channel=True, tumour=tumour)
    return 100*(t-b)/b, ex, ch

print("LYMPHOMA, by dosing interval (30 kg dog from age 10, baseline 5.36% lymphoma death)")
print(f"{'schedule':16s} {'PK':12s} {'engage':>7s} {'suppress':>9s} {'lymphoma':>9s}")
for name, iv in (("weekly",168.0), ("every 5 days",120.0), ("every 3 days",72.0),
                 ("every other day",48.0), ("daily",24.0)):
    for scen in ("enteric_patent","immediate_release"):
        r, ex, _ = score(iv, scen)
        print(f"{name:16s} {scen[:11]:12s} {ex.mtorc1_engagement:7.3f} "
              f"{ex.lymphocyte_suppression:9.3f} {r:+8.1f}%")

print("\nSENSITIVITY on the two softest parameters, weekly, enteric PK")
for ebv in (0.48, 0.67, 0.90):
    t = o.canine_lymphoma_type(ebv_positive_fraction=ebv)
    r, _, _ = score(168.0, tumour=t)
    print(f"  EBV-positive share of PTLD {ebv:.2f} (transferable {1-ebv:.2f}): {r:+6.2f}%")
for label, shares in (("all breeds", None),
                      ("boxer, T-cell heavy", {"b_cell":0.25,"t_cell_high_grade":0.60,"t_zone":0.15}),
                      ("rottweiler, B-cell", {"b_cell":0.95,"t_cell_high_grade":0.03,"t_zone":0.02})):
    t = o.canine_lymphoma_type(subtype_shares=shares)
    r, _, _ = score(168.0, tumour=t)
    print(f"  subtype mix {label:22s} (promotion x{t.promotion_multiplier:.2f}): {r:+6.2f}%")
for im in (1.0, 2.0, 4.0):
    t = o.canine_lymphoma_type(immune_multiplier=im)
    r, _, _ = score(168.0, tumour=t)
    print(f"  lymphoid immune weight x{im:.1f}: {r:+6.2f}%")

print("\nWHERE IT FLIPS: exposure multiplier needed to make weekly dosing harmful")
for scen in ("enteric_patent","immediate_release"):
    flipped = None
    for mult in (1,2,3,4,6,8,12,16,24,32,48,64):
        r, _, _ = score(168.0, scen, mult=float(mult))
        if r > 0: flipped = mult; break
    print(f"  {scen:18s}: {'x'+str(flipped) if flipped else 'never, up to x64'}")
