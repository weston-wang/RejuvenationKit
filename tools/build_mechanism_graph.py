"""Build the signed mechanism graph shipped with :mod:`rejuvenatekit.synergy`.

The graph is a coarse, auditable map of the molecular and physiological nodes that
canine anti-aging interventions are claimed to act on. Every edge carries a sign, a
confidence in [0, 1] and a short source tag. Confidence is an honest prior on whether
the edge exists at all in dog tissue, not an effect size.

Run: ``python tools/build_mechanism_graph.py`` (writes knowledge/mechanism_graph.json).
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = (
    Path(__file__).resolve().parents[1] / "src/rejuvenatekit/synergy/knowledge/mechanism_graph.json"
)

# node: (layer, hallmark, response_time_constant_days)
# The time constant is the first-order lag between a sustained exposure change and the
# node reaching ~63% of its new steady state. It is a prior, with a wide interval set in
# pk.py; it drives the DSP layer's effect bandwidth.
NODES: dict[str, tuple[str, str, float]] = {
    # nutrient sensing
    "AMPK": ("signaling", "deregulated_nutrient_sensing", 0.5),
    "MTORC1": ("signaling", "deregulated_nutrient_sensing", 1.0),
    "IGF1": ("endocrine", "deregulated_nutrient_sensing", 14.0),
    "INSULIN_SIGNALING": ("signaling", "deregulated_nutrient_sensing", 3.0),
    "GLP1": ("endocrine", "deregulated_nutrient_sensing", 0.3),
    "FOXO3": ("transcription", "deregulated_nutrient_sensing", 2.0),
    # NAD and sirtuins
    "NAD_POOL": ("metabolite", "mitochondrial_dysfunction", 2.0),
    "NAMPT": ("enzyme", "mitochondrial_dysfunction", 3.0),
    "CD38_NADASE": ("enzyme", "altered_intercellular_communication", 3.0),
    "SIRT1": ("enzyme", "epigenetic_alteration", 2.0),
    "SIRT3": ("enzyme", "mitochondrial_dysfunction", 3.0),
    "PGC1A": ("transcription", "mitochondrial_dysfunction", 7.0),
    "MITOBIOGENESIS": ("process", "mitochondrial_dysfunction", 21.0),
    "ETC_COMPLEX_I": ("complex", "mitochondrial_dysfunction", 14.0),
    "ETC_ELECTRON_CARRIER": ("complex", "mitochondrial_dysfunction", 10.0),
    "ROS_MITO": ("metabolite", "mitochondrial_dysfunction", 0.2),
    # redox
    "KEAP1": ("signaling", "mitochondrial_dysfunction", 0.5),
    "NRF2": ("transcription", "mitochondrial_dysfunction", 1.0),
    "GSH_POOL": ("metabolite", "mitochondrial_dysfunction", 1.5),
    "CYSTEINE_POOL": ("metabolite", "mitochondrial_dysfunction", 0.5),
    "GLYCINE_POOL": ("metabolite", "mitochondrial_dysfunction", 0.5),
    "SOD": ("enzyme", "mitochondrial_dysfunction", 3.0),
    "CATALASE": ("enzyme", "mitochondrial_dysfunction", 3.0),
    "OXIDATIVE_DAMAGE": ("process", "genomic_instability", 30.0),
    # proteostasis
    "AUTOPHAGY": ("process", "disabled_macroautophagy", 1.0),
    "MITOPHAGY": ("process", "disabled_macroautophagy", 3.0),
    "EIF5A_HYPUSINATION": ("process", "loss_of_proteostasis", 5.0),
    "PROTEIN_AGGREGATES": ("process", "loss_of_proteostasis", 60.0),
    # senescence and inflammation
    "SENESCENT_BURDEN": ("process", "cellular_senescence", 45.0),
    "BCL2_BCLXL": ("protein", "cellular_senescence", 1.0),
    "CDKN2A_P16": ("transcription", "cellular_senescence", 30.0),
    "SASP": ("process", "altered_intercellular_communication", 14.0),
    "NFKB": ("transcription", "altered_intercellular_communication", 0.5),
    "IL6": ("cytokine", "altered_intercellular_communication", 1.0),
    "TNF": ("cytokine", "altered_intercellular_communication", 1.0),
    "IL1B": ("cytokine", "altered_intercellular_communication", 1.0),
    "PTGS2_COX2": ("enzyme", "altered_intercellular_communication", 0.5),
    "ALOX5_LOX": ("enzyme", "altered_intercellular_communication", 0.5),
    "RESOLVINS": ("metabolite", "altered_intercellular_communication", 14.0),
    "MEMBRANE_PUFA": ("structure", "altered_intercellular_communication", 30.0),
    # joint
    "MMP13": ("enzyme", "altered_intercellular_communication", 7.0),
    "ADAMTS5": ("enzyme", "altered_intercellular_communication", 7.0),
    "CARTILAGE_COLLAGEN_II": ("structure", "stem_cell_exhaustion", 90.0),
    "JOINT_PAIN": ("outcome", "clinical", 10.0),
    "TREG_ORAL_TOLERANCE": ("immune", "altered_intercellular_communication", 21.0),
    # brain
    "CHOLINERGIC": ("signaling", "clinical", 1.0),
    "PS_MEMBRANE": ("structure", "clinical", 21.0),
    "BDNF": ("protein", "clinical", 7.0),
    "AMYLOID_BURDEN": ("process", "loss_of_proteostasis", 120.0),
    "COGNITION": ("outcome", "clinical", 30.0),
    "CIRCADIAN_BMAL1": ("transcription", "epigenetic_alteration", 1.0),
    "MTNR1A": ("receptor", "clinical", 0.2),
    "GABA_A": ("receptor", "clinical", 0.1),
    "SEROTONIN": ("metabolite", "clinical", 0.5),
    # muscle and energy
    "MUSCLE_PROTEIN_SYNTHESIS": ("process", "stem_cell_exhaustion", 7.0),
    "MYOSTATIN": ("protein", "stem_cell_exhaustion", 14.0),
    "MUSCLE_MASS": ("outcome", "clinical", 60.0),
    "CREATINE_PHOSPHATE": ("metabolite", "clinical", 14.0),
    "CPT1_FAO": ("enzyme", "mitochondrial_dysfunction", 7.0),
    "KETONE_BHB": ("metabolite", "mitochondrial_dysfunction", 0.3),
    "BRAIN_ENERGY": ("process", "clinical", 7.0),
    # body composition
    "ADIPOSITY": ("outcome", "deregulated_nutrient_sensing", 90.0),
    "LIFESPAN": ("outcome", "clinical", 365.0),
    # gut
    "SCFA_BUTYRATE": ("metabolite", "dysbiosis", 1.0),
    "TIGHT_JUNCTION": ("structure", "dysbiosis", 7.0),
    "LPS_TRANSLOCATION": ("process", "dysbiosis", 3.0),
    "TLR4": ("receptor", "dysbiosis", 0.5),
    "MUCUS_LAYER": ("structure", "dysbiosis", 7.0),
    "IGA_MUCOSAL": ("immune", "dysbiosis", 14.0),
    # organ-specific
    "KIDNEY_PHOSPHATE_LOAD": ("process", "clinical", 30.0),
    "LIVER_OXIDATIVE_STRESS": ("process", "clinical", 14.0),
    "TELOMERE": ("structure", "telomere_attrition", 180.0),
    # ADME nodes: they change another agent's exposure, not the host phenotype.
    "CYP3A_CANINE": ("adme", "adme", 1.0),
    "ABCB1_PGP": ("adme", "adme", 1.0),
    "UGT_GLUCURONIDATION": ("adme", "adme", 1.0),
    "SULT": ("adme", "adme", 1.0),
    "GI_LIPID_ABSORPTION": ("adme", "adme", 0.3),
}

# (source, target, sign, confidence, source_tag)
EDGES: list[tuple[str, str, int, float, str]] = [
    ("AMPK", "MTORC1", -1, 0.90, "textbook"),
    ("AMPK", "AUTOPHAGY", +1, 0.90, "textbook"),
    ("AMPK", "PGC1A", +1, 0.80, "textbook"),
    ("AMPK", "CPT1_FAO", +1, 0.75, "textbook"),
    ("MTORC1", "AUTOPHAGY", -1, 0.95, "textbook"),
    ("MTORC1", "MUSCLE_PROTEIN_SYNTHESIS", +1, 0.90, "textbook"),
    ("MTORC1", "SENESCENT_BURDEN", +1, 0.55, "mouse"),
    ("INSULIN_SIGNALING", "MTORC1", +1, 0.85, "textbook"),
    ("IGF1", "MTORC1", +1, 0.80, "textbook"),
    ("IGF1", "FOXO3", -1, 0.75, "textbook"),
    ("GLP1", "ADIPOSITY", -1, 0.60, "human"),
    ("FOXO3", "SOD", +1, 0.60, "mouse"),
    ("FOXO3", "AUTOPHAGY", +1, 0.65, "mouse"),
    ("NAMPT", "NAD_POOL", +1, 0.90, "textbook"),
    ("NAD_POOL", "SIRT1", +1, 0.80, "in_vitro"),
    ("NAD_POOL", "SIRT3", +1, 0.75, "in_vitro"),
    ("CIRCADIAN_BMAL1", "NAMPT", +1, 0.60, "mouse"),
    ("SIRT1", "PGC1A", +1, 0.75, "mouse"),
    ("SIRT1", "NFKB", -1, 0.65, "in_vitro"),
    ("SIRT1", "FOXO3", +1, 0.65, "in_vitro"),
    ("SIRT1", "AUTOPHAGY", +1, 0.60, "in_vitro"),
    ("SIRT3", "ROS_MITO", -1, 0.65, "mouse"),
    ("PGC1A", "MITOBIOGENESIS", +1, 0.85, "textbook"),
    ("MITOBIOGENESIS", "ETC_COMPLEX_I", +1, 0.70, "textbook"),
    ("ETC_ELECTRON_CARRIER", "ETC_COMPLEX_I", +1, 0.60, "biochem"),
    ("ETC_COMPLEX_I", "ROS_MITO", +1, 0.55, "biochem"),
    ("ETC_ELECTRON_CARRIER", "ROS_MITO", -1, 0.50, "in_vitro"),
    ("ROS_MITO", "NRF2", +1, 0.60, "in_vitro"),
    ("ROS_MITO", "OXIDATIVE_DAMAGE", +1, 0.80, "textbook"),
    ("KEAP1", "NRF2", -1, 0.90, "textbook"),
    ("NRF2", "GSH_POOL", +1, 0.80, "textbook"),
    ("NRF2", "SOD", +1, 0.65, "mouse"),
    ("NRF2", "CATALASE", +1, 0.65, "mouse"),
    ("CYSTEINE_POOL", "GSH_POOL", +1, 0.85, "biochem"),
    ("GLYCINE_POOL", "GSH_POOL", +1, 0.80, "biochem"),
    ("GSH_POOL", "ROS_MITO", -1, 0.70, "biochem"),
    ("GSH_POOL", "OXIDATIVE_DAMAGE", -1, 0.75, "biochem"),
    ("GSH_POOL", "LIVER_OXIDATIVE_STRESS", -1, 0.70, "dog"),
    ("SOD", "ROS_MITO", -1, 0.70, "biochem"),
    ("CATALASE", "ROS_MITO", -1, 0.60, "biochem"),
    ("OXIDATIVE_DAMAGE", "SENESCENT_BURDEN", +1, 0.55, "in_vitro"),
    ("OXIDATIVE_DAMAGE", "AMYLOID_BURDEN", +1, 0.55, "dog"),
    ("OXIDATIVE_DAMAGE", "PROTEIN_AGGREGATES", +1, 0.60, "in_vitro"),
    ("AUTOPHAGY", "PROTEIN_AGGREGATES", -1, 0.70, "mouse"),
    ("AUTOPHAGY", "MITOPHAGY", +1, 0.70, "textbook"),
    ("AUTOPHAGY", "SENESCENT_BURDEN", -1, 0.50, "in_vitro"),
    ("MITOPHAGY", "ROS_MITO", -1, 0.60, "in_vitro"),
    ("EIF5A_HYPUSINATION", "AUTOPHAGY", +1, 0.55, "in_vitro"),
    ("PROTEIN_AGGREGATES", "AMYLOID_BURDEN", +1, 0.60, "dog"),
    ("BCL2_BCLXL", "SENESCENT_BURDEN", +1, 0.70, "mouse"),
    ("CDKN2A_P16", "SENESCENT_BURDEN", +1, 0.80, "mouse"),
    ("SENESCENT_BURDEN", "SASP", +1, 0.85, "mouse"),
    ("SASP", "NFKB", +1, 0.75, "in_vitro"),
    ("NFKB", "SASP", +1, 0.70, "in_vitro"),
    ("NFKB", "IL6", +1, 0.85, "textbook"),
    ("NFKB", "TNF", +1, 0.85, "textbook"),
    ("NFKB", "IL1B", +1, 0.85, "textbook"),
    ("NFKB", "PTGS2_COX2", +1, 0.80, "textbook"),
    ("TLR4", "NFKB", +1, 0.90, "textbook"),
    ("LPS_TRANSLOCATION", "TLR4", +1, 0.85, "mouse"),
    ("TIGHT_JUNCTION", "LPS_TRANSLOCATION", -1, 0.75, "mouse"),
    ("MUCUS_LAYER", "LPS_TRANSLOCATION", -1, 0.60, "mouse"),
    ("SCFA_BUTYRATE", "TIGHT_JUNCTION", +1, 0.70, "mouse"),
    ("SCFA_BUTYRATE", "NFKB", -1, 0.55, "in_vitro"),
    ("SCFA_BUTYRATE", "TREG_ORAL_TOLERANCE", +1, 0.60, "mouse"),
    ("IGA_MUCOSAL", "LPS_TRANSLOCATION", -1, 0.50, "mouse"),
    ("IL1B", "MMP13", +1, 0.80, "in_vitro"),
    ("IL1B", "ADAMTS5", +1, 0.70, "in_vitro"),
    ("TNF", "MMP13", +1, 0.65, "in_vitro"),
    ("MMP13", "CARTILAGE_COLLAGEN_II", -1, 0.80, "in_vitro"),
    ("ADAMTS5", "CARTILAGE_COLLAGEN_II", -1, 0.70, "in_vitro"),
    ("CARTILAGE_COLLAGEN_II", "JOINT_PAIN", -1, 0.60, "dog"),
    ("PTGS2_COX2", "JOINT_PAIN", +1, 0.80, "dog"),
    ("ALOX5_LOX", "JOINT_PAIN", +1, 0.60, "human"),
    ("ALOX5_LOX", "NFKB", +1, 0.50, "in_vitro"),
    ("TREG_ORAL_TOLERANCE", "IL1B", -1, 0.55, "human"),
    ("TREG_ORAL_TOLERANCE", "JOINT_PAIN", -1, 0.55, "dog"),
    ("MEMBRANE_PUFA", "RESOLVINS", +1, 0.70, "human"),
    ("MEMBRANE_PUFA", "PTGS2_COX2", -1, 0.55, "in_vitro"),
    ("MEMBRANE_PUFA", "PS_MEMBRANE", +1, 0.55, "mouse"),
    ("RESOLVINS", "NFKB", -1, 0.60, "in_vitro"),
    ("RESOLVINS", "JOINT_PAIN", -1, 0.55, "dog"),
    ("PS_MEMBRANE", "CHOLINERGIC", +1, 0.55, "human"),
    ("CHOLINERGIC", "COGNITION", +1, 0.70, "dog"),
    ("BDNF", "COGNITION", +1, 0.60, "mouse"),
    ("AMYLOID_BURDEN", "COGNITION", -1, 0.65, "dog"),
    ("BRAIN_ENERGY", "COGNITION", +1, 0.60, "dog"),
    ("KETONE_BHB", "BRAIN_ENERGY", +1, 0.75, "dog"),
    ("KETONE_BHB", "NFKB", -1, 0.50, "in_vitro"),
    ("CPT1_FAO", "KETONE_BHB", +1, 0.65, "biochem"),
    ("ETC_COMPLEX_I", "BRAIN_ENERGY", +1, 0.55, "biochem"),
    ("MTNR1A", "CIRCADIAN_BMAL1", +1, 0.60, "mouse"),
    ("CIRCADIAN_BMAL1", "COGNITION", +1, 0.40, "mouse"),
    ("GABA_A", "COGNITION", +1, 0.30, "human"),
    ("SEROTONIN", "COGNITION", +1, 0.30, "human"),
    ("MYOSTATIN", "MUSCLE_PROTEIN_SYNTHESIS", -1, 0.70, "dog"),
    ("MUSCLE_PROTEIN_SYNTHESIS", "MUSCLE_MASS", +1, 0.80, "textbook"),
    ("CREATINE_PHOSPHATE", "MUSCLE_MASS", +1, 0.40, "human"),
    ("MUSCLE_MASS", "LIFESPAN", +1, 0.40, "human"),
    ("ADIPOSITY", "NFKB", +1, 0.65, "dog"),
    ("ADIPOSITY", "IGF1", +1, 0.55, "human"),
    ("ADIPOSITY", "JOINT_PAIN", +1, 0.70, "dog"),
    ("ADIPOSITY", "LIFESPAN", -1, 0.80, "dog"),
    ("SENESCENT_BURDEN", "LIFESPAN", -1, 0.50, "mouse"),
    ("OXIDATIVE_DAMAGE", "LIFESPAN", -1, 0.35, "mouse"),
    ("COGNITION", "LIFESPAN", +1, 0.30, "dog"),
    ("AUTOPHAGY", "LIFESPAN", +1, 0.45, "mouse"),
    ("MTORC1", "LIFESPAN", -1, 0.60, "mouse"),
    ("KIDNEY_PHOSPHATE_LOAD", "LIFESPAN", -1, 0.60, "dog"),
    ("TELOMERE", "SENESCENT_BURDEN", -1, 0.50, "human"),
    ("LIVER_OXIDATIVE_STRESS", "LIFESPAN", -1, 0.30, "dog"),
    # Added 2026-12 from the per-agent literature pass (see knowledge/annotation_evidence.json).
    ("MITOPHAGY", "MUSCLE_MASS", +1, 0.30, "human"),
    ("EIF5A_HYPUSINATION", "COGNITION", +1, 0.30, "mouse"),
    # Added 2026-12: the feedback loops. Without a loop, a saturating network can only be
    # additive or redundant, because two inputs to the same node share one tanh. A loop is
    # what lets one agent change how much the other is worth: relieving a brake, or
    # breaking a vicious circle. Each of these is a textbook or well-replicated loop that
    # the first graph simply did not carry.
    #
    # mTORC1 -> S6K1 -> IRS-1 serine phosphorylation is the canonical negative feedback on
    # insulin signalling, and it is why mTORC1 inhibition improves insulin sensitivity in
    # the tissues where the feedback dominates.
    ("MTORC1", "INSULIN_SIGNALING", -1, 0.70, "textbook"),
    # Paracrine senescence: the SASP drives neighbouring cells into senescence, so
    # senescent burden feeds itself. A senolytic and a SASP inhibitor each weaken the other
    # arm of the same circle.
    ("SASP", "SENESCENT_BURDEN", +1, 0.60, "mouse"),
    # CD38 is induced by inflammatory signalling and is the main NAD consumer in aged
    # tissue, so inflammation drains NAD. This is why an NAD precursor alone does less in an
    # inflamed animal than its pharmacology suggests.
    ("NFKB", "CD38_NADASE", +1, 0.70, "mouse"),
    ("CD38_NADASE", "NAD_POOL", -1, 0.75, "mouse"),
    # The NAD salvage loop: SIRT1 raises NAMPT transcription, which regenerates NAD.
    ("SIRT1", "NAMPT", +1, 0.50, "mouse"),
    # Mitochondrial ROS activate NF-kB, closing the oxidative-inflammatory circle that an
    # antioxidant and an anti-inflammatory each enter from one side.
    ("ROS_MITO", "NFKB", +1, 0.60, "mouse"),
]

HALLMARKS = sorted({meta[1] for meta in NODES.values()})


def main() -> None:
    """Run the script."""
    known = set(NODES)
    bad = [(s, t) for s, t, *_ in EDGES if s not in known or t not in known]
    if bad:
        raise SystemExit(f"edges reference unknown nodes: {bad}")
    payload = {
        "schema_version": 1,
        "description": (
            "Signed, coarse mechanism graph for canine anti-aging interventions. "
            "Confidence is a prior that the edge exists in dog tissue, not an effect size."
        ),
        "hallmarks": HALLMARKS,
        "nodes": [
            {
                "id": node,
                "layer": layer,
                "hallmark": hallmark,
                "response_tau_days": tau,
            }
            for node, (layer, hallmark, tau) in sorted(NODES.items())
        ],
        "edges": [
            {
                "source": source,
                "target": target,
                "sign": sign,
                "confidence": confidence,
                "evidence_tier": tag,
            }
            for source, target, sign, confidence, tag in EDGES
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} nodes={len(NODES)} edges={len(EDGES)}")


if __name__ == "__main__":
    main()
