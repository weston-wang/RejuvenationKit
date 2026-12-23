"""Build the curated agent annotation table for :mod:`rejuvenatekit.synergy`.

Each annotation maps one entry of the canine anti-aging supplement catalog onto

* nodes of the mechanism graph, with a sign and a confidence,
* a pharmacokinetic class used by the DSP layer,
* a microbial role used by the microbiology layer,
* for a blend or a tested combination, the catalog ids of its components.

Confidence is a prior that the action exists in a dog at a practical oral dose. It is
deliberately low for actions known only from cell culture at concentrations oral dosing
cannot reach. Curation is from the per-entry evidence files in the project catalog plus
standard pharmacology; four agents were grounded against ChEMBL v34 (see PROVENANCE).

Run: ``python tools/build_agent_annotations.py``
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = (
    Path(__file__).resolve().parents[1]
    / "src/rejuvenatekit/synergy/knowledge/agent_annotations.json"
)

PROVENANCE = {
    "catalog": "dog anti-aging supplement catalog, 161 entries, evidence files 2026-12-23",
    "chembl_grounded": {
        "142-rapamycin": {
            "molecule_chembl_id": "CHEMBL413",
            "target_chembl_id": "CHEMBL1902",
            "mechanism_of_action": "FK506-binding protein 1A inhibitor",
        },
        "024-melatonin": {
            "molecule_chembl_id": "CHEMBL45",
            "target_chembl_id": "CHEMBL2094268",
            "mechanism_of_action": "Melatonin receptor agonist",
        },
        "141-metformin-acarbose-sglt2-inhibitors": {
            "molecule_chembl_id": "CHEMBL1431",
            "note": "metformin; acarbose CHEMBL404271",
        },
    },
    "chembl_release": "ChEMBL v34 via MCP server",
    "curation_note": (
        "Most catalog entries are nutrients, botanicals or blends with no ChEMBL "
        "mechanism-of-action record, so their node assignments come from the catalog "
        "evidence files and standard pharmacology, not from a structured database."
    ),
}

# Pharmacokinetic classes. half_life_h and bioavailability are dog-oriented priors with a
# geometric standard deviation; the DSP layer samples from them.
PK_CLASSES: dict[str, dict[str, object]] = {
    "small_polar": {
        "half_life_h": 3.0,
        "gsd": 1.8,
        "bioavailability": 0.5,
        "absorption_half_life_h": 0.5,
        "notes": "water-soluble small molecule, renal clearance",
    },
    "polyphenol": {
        "half_life_h": 1.5,
        "gsd": 2.2,
        "bioavailability": 0.05,
        "absorption_half_life_h": 0.7,
        "notes": "extensive first-pass glucuronidation and sulfation, low systemic exposure",
    },
    "lipophilic_vitamin": {
        "half_life_h": 72.0,
        "gsd": 2.0,
        "bioavailability": 0.3,
        "absorption_half_life_h": 2.0,
        "notes": "fat-soluble, tissue depot, needs dietary fat",
    },
    "fatty_acid": {
        "half_life_h": 48.0,
        "gsd": 1.6,
        "bioavailability": 0.9,
        "absorption_half_life_h": 2.0,
        "notes": "incorporated into membranes, slow turnover",
    },
    "amino_acid": {
        "half_life_h": 2.0,
        "gsd": 1.6,
        "bioavailability": 0.8,
        "absorption_half_life_h": 0.4,
        "notes": "rapid pool equilibration",
    },
    "mineral": {
        "half_life_h": 120.0,
        "gsd": 2.5,
        "bioavailability": 0.25,
        "absorption_half_life_h": 1.5,
        "notes": "regulated absorption, body stores",
    },
    "drug": {
        "half_life_h": 12.0,
        "gsd": 2.0,
        "bioavailability": 0.4,
        "absorption_half_life_h": 0.7,
        "notes": "per-agent override expected",
    },
    "gut_local": {
        "half_life_h": 8.0,
        "gsd": 2.0,
        "bioavailability": 0.02,
        "absorption_half_life_h": 1.0,
        "notes": "acts in the lumen, systemic exposure negligible",
    },
    "probiotic": {
        "half_life_h": 20.0,
        "gsd": 1.5,
        "bioavailability": 0.01,
        "absorption_half_life_h": 2.0,
        "notes": (
            "colonisation washout, not absorption; exposure is luminal, so the nominal "
            "bioavailability only carries the waveform"
        ),
    },
    "macronutrient": {
        "half_life_h": 240.0,
        "gsd": 1.5,
        "bioavailability": 1.0,
        "absorption_half_life_h": 4.0,
        "notes": "dietary pattern, effectively continuous",
    },
    "peptide": {
        "half_life_h": 1.0,
        "gsd": 2.0,
        "bioavailability": 0.05,
        "absorption_half_life_h": 0.5,
        "notes": "digested; oral exposure mostly as amino acids",
    },
}

# id -> curated annotation.
# targets: (node, sign, confidence). doses_per_day: usual regimen. pk: class or override dict.
A: dict[str, dict[str, object]] = {
    "001-antioxidant-mitochondrial-cofactor-diet-vitamins-e": {
        "pk": "macronutrient",
        "doses_per_day": 2,
        "components": [
            "031-vitamin-e",
            "149-alpha-lipoic-acid-human-capsules",
            "134-acetyl-l-carnitine-alone",
        ],
        "targets": [
            ("OXIDATIVE_DAMAGE", -1, 0.7),
            ("ETC_COMPLEX_I", +1, 0.5),
            ("CPT1_FAO", +1, 0.5),
            ("AMYLOID_BURDEN", -1, 0.6),
            ("COGNITION", +1, 0.7),
        ],
    },
    "002-avoid-overweight-in-middle-age": {
        "pk": "macronutrient",
        "doses_per_day": 2,
        "targets": [("ADIPOSITY", -1, 0.9), ("LIFESPAN", +1, 0.8)],
    },
    "003-keep-the-dog-lean-about-25-less-food-than-free-fee": {
        "pk": "macronutrient",
        "doses_per_day": 2,
        "targets": [
            ("ADIPOSITY", -1, 0.9),
            ("AMPK", +1, 0.6),
            ("MTORC1", -1, 0.6),
            ("IGF1", -1, 0.5),
            ("LIFESPAN", +1, 0.85),
            ("JOINT_PAIN", -1, 0.7),
        ],
    },
    "004-omega-3-epa-dha-fish-oil": {
        "pk": "fatty_acid",
        "doses_per_day": 1,
        "targets": [
            ("MEMBRANE_PUFA", +1, 0.9),
            ("RESOLVINS", +1, 0.6),
            ("JOINT_PAIN", -1, 0.7),
            ("PTGS2_COX2", -1, 0.5),
        ],
    },
    "005-algal-dha-epa-oil": {
        "pk": "fatty_acid",
        "doses_per_day": 1,
        "targets": [("MEMBRANE_PUFA", +1, 0.85), ("RESOLVINS", +1, 0.5)],
    },
    "006-protein-adequacy": {
        "pk": "macronutrient",
        "doses_per_day": 2,
        "targets": [
            ("MUSCLE_PROTEIN_SYNTHESIS", +1, 0.8),
            ("MUSCLE_MASS", +1, 0.7),
            ("MTORC1", +1, 0.6),
        ],
    },
    "007-mct-diet-with-about-5-5-or-oil": {
        "pk": "macronutrient",
        "doses_per_day": 2,
        "targets": [("KETONE_BHB", +1, 0.8), ("BRAIN_ENERGY", +1, 0.7), ("COGNITION", +1, 0.6)],
    },
    "008-aktivait": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "components": [
            "149-alpha-lipoic-acid-human-capsules",
            "134-acetyl-l-carnitine-alone",
            "022-n-acetylcysteine",
            "031-vitamin-e",
            "039-coq10-ubiquinone-or-ubiquinol",
            "015-phosphatidylserine-alone-or-in-senilife-type-blend",
        ],
        "targets": [("OXIDATIVE_DAMAGE", -1, 0.5), ("COGNITION", +1, 0.5), ("CPT1_FAO", +1, 0.4)],
    },
    "009-cbd": {
        "pk": {"class": "lipophilic_vitamin", "half_life_h": 4.0, "bioavailability": 0.13},
        "doses_per_day": 2,
        "targets": [
            ("JOINT_PAIN", -1, 0.6),
            ("NFKB", -1, 0.4),
            ("LIVER_OXIDATIVE_STRESS", +1, 0.5),
        ],
    },
    "010-green-lipped-mussel": {
        "pk": "fatty_acid",
        "doses_per_day": 1,
        "targets": [("MEMBRANE_PUFA", +1, 0.6), ("ALOX5_LOX", -1, 0.5), ("JOINT_PAIN", -1, 0.6)],
    },
    "011-krill-oil-krill-meal": {
        "pk": "fatty_acid",
        "doses_per_day": 1,
        "microbial": {
            "role": "absorption_modifier",
            "modifies": "GI_LIPID_ABSORPTION",
            "factor": 1.3,
        },
        "targets": [
            ("MEMBRANE_PUFA", +1, 0.8),
            ("GI_LIPID_ABSORPTION", +1, 0.5),
            ("OXIDATIVE_DAMAGE", -1, 0.4),
        ],
    },
    "012-lipoic-acid-acetyl-l-carnitine": {
        "pk": "small_polar",
        "doses_per_day": 2,
        "components": ["149-alpha-lipoic-acid-human-capsules", "134-acetyl-l-carnitine-alone"],
        "targets": [
            ("ETC_COMPLEX_I", +1, 0.5),
            ("CPT1_FAO", +1, 0.6),
            ("ROS_MITO", -1, 0.5),
            ("COGNITION", +1, 0.4),
        ],
    },
    "013-mct-oil-add-on-in-epileptic-dogs": {
        "pk": "macronutrient",
        "doses_per_day": 2,
        "targets": [("KETONE_BHB", +1, 0.8), ("BRAIN_ENERGY", +1, 0.6)],
    },
    "014-omega-3-coq10-low-dose-supplement": {
        "pk": "fatty_acid",
        "doses_per_day": 1,
        "components": ["004-omega-3-epa-dha-fish-oil", "039-coq10-ubiquinone-or-ubiquinol"],
        "targets": [("MEMBRANE_PUFA", +1, 0.6), ("ETC_ELECTRON_CARRIER", +1, 0.4)],
    },
    "015-phosphatidylserine-alone-or-in-senilife-type-blend": {
        "pk": "lipophilic_vitamin",
        "doses_per_day": 1,
        "targets": [("PS_MEMBRANE", +1, 0.6), ("CHOLINERGIC", +1, 0.4), ("COGNITION", +1, 0.5)],
    },
    "016-same-s-adenosylmethionine": {
        "pk": {"class": "small_polar", "half_life_h": 1.7, "bioavailability": 0.05},
        "doses_per_day": 1,
        "targets": [
            ("CYSTEINE_POOL", +1, 0.5),
            ("GSH_POOL", +1, 0.6),
            ("LIVER_OXIDATIVE_STRESS", -1, 0.6),
            ("COGNITION", +1, 0.4),
        ],
    },
    "017-senilife": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "components": [
            "015-phosphatidylserine-alone-or-in-senilife-type-blend",
            "097-ginkgo",
            "031-vitamin-e",
            "111-resveratrol",
        ],
        "targets": [("COGNITION", +1, 0.5), ("OXIDATIVE_DAMAGE", -1, 0.4)],
    },
    "018-uc-ii-boswellia": {
        "pk": "peptide",
        "doses_per_day": 1,
        "components": ["019-undenatured-type-ii-collagen-uc-ii", "055-boswellia-alone"],
        "targets": [
            ("TREG_ORAL_TOLERANCE", +1, 0.5),
            ("ALOX5_LOX", -1, 0.4),
            ("JOINT_PAIN", -1, 0.5),
        ],
    },
    "019-undenatured-type-ii-collagen-uc-ii": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [
            ("TREG_ORAL_TOLERANCE", +1, 0.6),
            ("JOINT_PAIN", -1, 0.5),
            ("CARTILAGE_COLLAGEN_II", +1, 0.3),
        ],
    },
    "020-weight-loss-probiotics-lp3-br3": {
        "pk": "probiotic",
        "doses_per_day": 1,
        "microbial": {"role": "probiotic", "taxa": ["Lactobacillus", "Bifidobacterium"]},
        "targets": [("SCFA_BUTYRATE", +1, 0.4), ("ADIPOSITY", -1, 0.4)],
    },
    "021-limit-phosphorus-in-kidney-disease-keep-protein-ad": {
        "pk": "macronutrient",
        "doses_per_day": 2,
        "targets": [("KIDNEY_PHOSPHATE_LOAD", -1, 0.85), ("LIFESPAN", +1, 0.6)],
    },
    "022-n-acetylcysteine": {
        "pk": {"class": "amino_acid", "half_life_h": 6.0, "bioavailability": 0.1},
        "doses_per_day": 2,
        "targets": [("CYSTEINE_POOL", +1, 0.8), ("NFKB", -1, 0.3)],
    },
    "023-lutein-zeaxanthin": {
        "pk": "lipophilic_vitamin",
        "doses_per_day": 1,
        "targets": [("OXIDATIVE_DAMAGE", -1, 0.4)],
    },
    "024-melatonin": {
        "pk": {"class": "small_polar", "half_life_h": 0.8, "bioavailability": 0.15},
        "doses_per_day": 1,
        "targets": [("MTNR1A", +1, 0.9), ("CIRCADIAN_BMAL1", +1, 0.5), ("ROS_MITO", -1, 0.3)],
    },
    "025-milk-thistle-silymarin": {
        "pk": "polyphenol",
        "doses_per_day": 2,
        "targets": [
            ("NRF2", +1, 0.5),
            ("LIVER_OXIDATIVE_STRESS", -1, 0.5),
            ("UGT_GLUCURONIDATION", -1, 0.3),
            ("CYP3A_CANINE", -1, 0.3),
        ],
    },
    "026-l-carnitine": {
        "pk": {"class": "amino_acid", "half_life_h": 15.0, "bioavailability": 0.15},
        "doses_per_day": 2,
        "targets": [("CPT1_FAO", +1, 0.6), ("MUSCLE_MASS", +1, 0.3), ("ADIPOSITY", -1, 0.3)],
    },
    "027-taurine": {
        "pk": "amino_acid",
        "doses_per_day": 2,
        "targets": [("ROS_MITO", -1, 0.3), ("MUSCLE_MASS", +1, 0.2)],
    },
    "028-vitamin-d3": {
        "pk": "lipophilic_vitamin",
        "doses_per_day": 1,
        "targets": [
            ("NFKB", -1, 0.3),
            ("MUSCLE_PROTEIN_SYNTHESIS", +1, 0.3),
            ("KIDNEY_PHOSPHATE_LOAD", +1, 0.4),
        ],
    },
    "029-b-vitamins-b12": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("GLYCINE_POOL", +1, 0.3), ("CYSTEINE_POOL", +1, 0.3)],
    },
    "030-selenium": {
        "pk": "mineral",
        "doses_per_day": 1,
        "targets": [("CATALASE", +1, 0.4), ("OXIDATIVE_DAMAGE", -1, 0.3)],
    },
    "031-vitamin-e": {
        "pk": "lipophilic_vitamin",
        "doses_per_day": 1,
        "targets": [
            ("OXIDATIVE_DAMAGE", -1, 0.6),
            ("MEMBRANE_PUFA", +1, 0.3),
            ("ROS_MITO", -1, 0.3),
        ],
    },
    "032-zinc": {
        "pk": "mineral",
        "doses_per_day": 1,
        "targets": [("SOD", +1, 0.5), ("IGA_MUCOSAL", +1, 0.3)],
    },
    "033-aged-garlic-extract-not-raw-garlic": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "microbial": {"role": "antimicrobial", "suppresses": ["Lactobacillus", "Bifidobacterium"]},
        "targets": [("NFKB", -1, 0.3), ("OXIDATIVE_DAMAGE", -1, 0.3)],
    },
    "034-antioxidant-mitochondrial-cofactor-omega-3-diet-sh": {
        "pk": "macronutrient",
        "doses_per_day": 2,
        "components": [
            "001-antioxidant-mitochondrial-cofactor-diet-vitamins-e",
            "004-omega-3-epa-dha-fish-oil",
        ],
        "targets": [
            ("OXIDATIVE_DAMAGE", -1, 0.6),
            ("MEMBRANE_PUFA", +1, 0.6),
            ("COGNITION", +1, 0.6),
        ],
    },
    "035-apoaequorin-jellyfish-protein": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [("COGNITION", +1, 0.15)],
    },
    "036-ashwagandha": {
        "pk": "polyphenol",
        "doses_per_day": 2,
        "targets": [("NFKB", -1, 0.3), ("COGNITION", +1, 0.2), ("GABA_A", +1, 0.2)],
    },
    "037-astaxanthin": {
        "pk": "lipophilic_vitamin",
        "doses_per_day": 1,
        "targets": [("ROS_MITO", -1, 0.4), ("OXIDATIVE_DAMAGE", -1, 0.4), ("NRF2", +1, 0.3)],
    },
    "038-boswellia-hemp-oil-ginger": {
        "pk": "polyphenol",
        "doses_per_day": 2,
        "components": ["055-boswellia-alone", "009-cbd"],
        "targets": [("ALOX5_LOX", -1, 0.4), ("JOINT_PAIN", -1, 0.4)],
    },
    "039-coq10-ubiquinone-or-ubiquinol": {
        "pk": {"class": "lipophilic_vitamin", "half_life_h": 34.0, "bioavailability": 0.05},
        "doses_per_day": 1,
        "targets": [
            ("ETC_ELECTRON_CARRIER", +1, 0.6),
            ("ROS_MITO", -1, 0.4),
            ("OXIDATIVE_DAMAGE", -1, 0.4),
        ],
    },
    "040-dha-epa-brain-sphingolipids": {
        "pk": "fatty_acid",
        "doses_per_day": 1,
        "targets": [("MEMBRANE_PUFA", +1, 0.7), ("PS_MEMBRANE", +1, 0.4), ("COGNITION", +1, 0.4)],
    },
    "041-eggshell-membrane": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [("JOINT_PAIN", -1, 0.4), ("CARTILAGE_COLLAGEN_II", +1, 0.3)],
    },
    "042-elk-velvet-antler": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [("JOINT_PAIN", -1, 0.3)],
    },
    "043-epiitalis-biota-orientalis-seed-oil-4cyte": {
        "pk": "fatty_acid",
        "doses_per_day": 1,
        "targets": [("CARTILAGE_COLLAGEN_II", +1, 0.3), ("JOINT_PAIN", -1, 0.4)],
    },
    "044-homotaurine": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("AMYLOID_BURDEN", -1, 0.3), ("GABA_A", +1, 0.3)],
    },
    "045-leap-years-ly-d6-2-senolytic-nad-precursor": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("SENESCENT_BURDEN", -1, 0.25), ("NAD_POOL", +1, 0.25)],
    },
    "046-oral-hyaluronic-acid": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [("JOINT_PAIN", -1, 0.3)],
    },
    "047-scfos-yeast-postbiotic": {
        "pk": "gut_local",
        "doses_per_day": 1,
        "microbial": {
            "role": "prebiotic",
            "feeds": ["Bifidobacterium", "Faecalibacterium", "Blautia"],
            "produces": ["SCFA_BUTYRATE"],
        },
        "targets": [
            ("SCFA_BUTYRATE", +1, 0.6),
            ("TIGHT_JUNCTION", +1, 0.4),
            ("IGA_MUCOSAL", +1, 0.3),
        ],
    },
    "048-spirulina": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [("IGA_MUCOSAL", +1, 0.3), ("OXIDATIVE_DAMAGE", -1, 0.2)],
    },
    "049-collagen-peptides": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [("GLYCINE_POOL", +1, 0.5), ("CARTILAGE_COLLAGEN_II", +1, 0.3)],
    },
    "050-creatine": {
        "pk": {"class": "amino_acid", "half_life_h": 3.0, "bioavailability": 0.9},
        "doses_per_day": 1,
        "targets": [("CREATINE_PHOSPHATE", +1, 0.7), ("MUSCLE_MASS", +1, 0.3)],
    },
    "051-ergothioneine": {
        "pk": {"class": "small_polar", "half_life_h": 720.0, "bioavailability": 0.6},
        "doses_per_day": 1,
        "targets": [("ROS_MITO", -1, 0.3), ("OXIDATIVE_DAMAGE", -1, 0.3)],
    },
    "052-glycine": {"pk": "amino_acid", "doses_per_day": 2, "targets": [("GLYCINE_POOL", +1, 0.8)]},
    "053-hmb": {
        "pk": "amino_acid",
        "doses_per_day": 2,
        "targets": [("MUSCLE_PROTEIN_SYNTHESIS", +1, 0.4), ("MTORC1", +1, 0.3)],
    },
    "054-spermidine": {
        "pk": {"class": "small_polar", "half_life_h": 6.0, "bioavailability": 0.1},
        "doses_per_day": 1,
        "microbial": {"role": "microbially_produced", "taxa": ["Bacteroides", "Blautia"]},
        "targets": [
            ("EIF5A_HYPUSINATION", +1, 0.5),
            ("AUTOPHAGY", +1, 0.5),
            ("MITOPHAGY", +1, 0.3),
        ],
    },
    "055-boswellia-alone": {
        "pk": "polyphenol",
        "doses_per_day": 2,
        "targets": [("ALOX5_LOX", -1, 0.5), ("NFKB", -1, 0.3), ("JOINT_PAIN", -1, 0.4)],
    },
    "056-curcumin-palmitoyl-glucosamine": {
        "pk": "polyphenol",
        "doses_per_day": 2,
        "components": ["057-curcumin-alone", "137-glucosamine-chondroitin"],
        "targets": [("NFKB", -1, 0.4), ("JOINT_PAIN", -1, 0.4)],
    },
    "057-curcumin-alone": {
        "pk": {"class": "polyphenol", "half_life_h": 1.5, "bioavailability": 0.01},
        "doses_per_day": 2,
        "targets": [
            ("NFKB", -1, 0.5),
            ("NRF2", +1, 0.4),
            ("PTGS2_COX2", -1, 0.4),
            ("UGT_GLUCURONIDATION", -1, 0.2),
        ],
    },
    "058-minimally-processed-human-grade-diet": {
        "pk": "macronutrient",
        "doses_per_day": 2,
        "targets": [("ADIPOSITY", -1, 0.3), ("SCFA_BUTYRATE", +1, 0.3)],
    },
    "059-quercetin": {
        "pk": {"class": "polyphenol", "half_life_h": 11.0, "bioavailability": 0.02},
        "doses_per_day": 1,
        "microbial": {"role": "antimicrobial", "suppresses": ["Lactobacillus"]},
        "targets": [
            ("BCL2_BCLXL", -1, 0.3),
            ("SENESCENT_BURDEN", -1, 0.25),
            ("NFKB", -1, 0.4),
            ("UGT_GLUCURONIDATION", -1, 0.3),
            ("ABCB1_PGP", -1, 0.3),
        ],
    },
    "060-red-ginseng-fiber": {
        "pk": "gut_local",
        "doses_per_day": 1,
        "microbial": {
            "role": "prebiotic",
            "feeds": ["Bifidobacterium"],
            "produces": ["SCFA_BUTYRATE"],
        },
        "targets": [("SCFA_BUTYRATE", +1, 0.3)],
    },
    "061-sulforaphane-broccoli-sprout": {
        "pk": {"class": "small_polar", "half_life_h": 2.0, "bioavailability": 0.7},
        "doses_per_day": 1,
        "microbial": {
            "role": "microbially_activated",
            "taxa": ["Bacteroides", "Enterococcus"],
            "precursor": "glucoraphanin",
        },
        "targets": [("KEAP1", -1, 0.6), ("NRF2", +1, 0.6), ("GSH_POOL", +1, 0.4)],
    },
    "062-bifidobacterium-lactis-cect-8145": {
        "pk": "probiotic",
        "doses_per_day": 1,
        "microbial": {"role": "probiotic", "taxa": ["Bifidobacterium"]},
        "targets": [
            ("SCFA_BUTYRATE", +1, 0.3),
            ("ADIPOSITY", -1, 0.3),
            ("TIGHT_JUNCTION", +1, 0.3),
        ],
    },
    "063-nucleotides-ahcc": {
        "pk": "gut_local",
        "doses_per_day": 1,
        "targets": [("IGA_MUCOSAL", +1, 0.3)],
    },
    "064-nucleotides-lactoferrin": {
        "pk": "peptide",
        "doses_per_day": 1,
        "microbial": {"role": "antimicrobial", "suppresses": ["Escherichia"]},
        "targets": [("IGA_MUCOSAL", +1, 0.3), ("LPS_TRANSLOCATION", -1, 0.3)],
    },
    "065-spray-dried-plasma": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [("IGA_MUCOSAL", +1, 0.3), ("TIGHT_JUNCTION", +1, 0.3)],
    },
    "066-akkermansia-pasteurized": {
        "pk": "probiotic",
        "doses_per_day": 1,
        "microbial": {"role": "probiotic", "taxa": ["Akkermansia"]},
        "targets": [("MUCUS_LAYER", +1, 0.4), ("TIGHT_JUNCTION", +1, 0.4), ("ADIPOSITY", -1, 0.3)],
    },
    "067-alpha-ketoglutarate-ca-akg": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("SENESCENT_BURDEN", -1, 0.2), ("OXIDATIVE_DAMAGE", -1, 0.2)],
    },
    "068-bacopa": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("CHOLINERGIC", +1, 0.3), ("COGNITION", +1, 0.2)],
    },
    "069-berberine": {
        "pk": {"class": "polyphenol", "half_life_h": 4.0, "bioavailability": 0.005},
        "doses_per_day": 2,
        "microbial": {
            "role": "antimicrobial",
            "suppresses": ["Escherichia", "Lactobacillus", "Akkermansia"],
        },
        "targets": [
            ("AMPK", +1, 0.5),
            ("MTORC1", -1, 0.3),
            ("ADIPOSITY", -1, 0.3),
            ("CYP3A_CANINE", -1, 0.4),
            ("ABCB1_PGP", -1, 0.3),
        ],
    },
    "070-betaine-tmg": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("GLYCINE_POOL", +1, 0.4), ("CYSTEINE_POOL", +1, 0.3)],
    },
    "071-carnosine-anserine": {
        "pk": "amino_acid",
        "doses_per_day": 1,
        "targets": [("OXIDATIVE_DAMAGE", -1, 0.3), ("COGNITION", +1, 0.2)],
    },
    "072-fisetin": {
        "pk": {"class": "polyphenol", "half_life_h": 3.0, "bioavailability": 0.02},
        "doses_per_day": 1,
        "targets": [("BCL2_BCLXL", -1, 0.3), ("SENESCENT_BURDEN", -1, 0.3), ("NFKB", -1, 0.3)],
    },
    "073-glynac": {
        "pk": "amino_acid",
        "doses_per_day": 2,
        "components": ["052-glycine", "022-n-acetylcysteine"],
        "targets": [("GLYCINE_POOL", +1, 0.7), ("CYSTEINE_POOL", +1, 0.7)],
    },
    "074-hydroxytyrosol-olive-leaf": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("NRF2", +1, 0.3), ("OXIDATIVE_DAMAGE", -1, 0.3)],
    },
    "075-lion-s-mane": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("BDNF", +1, 0.3), ("COGNITION", +1, 0.2)],
    },
    "076-mitoq": {
        "pk": {"class": "lipophilic_vitamin", "half_life_h": 8.0, "bioavailability": 0.1},
        "doses_per_day": 1,
        "targets": [("ROS_MITO", -1, 0.5), ("MITOPHAGY", +1, 0.3)],
    },
    "077-pentadecanoic-acid-c15-0": {
        "pk": "fatty_acid",
        "doses_per_day": 1,
        "targets": [("MEMBRANE_PUFA", +1, 0.2), ("AMPK", +1, 0.2)],
    },
    "078-saffron": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("SEROTONIN", +1, 0.3), ("OXIDATIVE_DAMAGE", -1, 0.2)],
    },
    "079-apigenin": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("NAD_POOL", +1, 0.25), ("NFKB", -1, 0.3), ("CYP3A_CANINE", -1, 0.25)],
    },
    "080-astragalus-cycloastragenol": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("TELOMERE", +1, 0.2)],
    },
    "081-black-ginseng-silkworm": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("OXIDATIVE_DAMAGE", -1, 0.2)],
    },
    "082-dog-derived-lactic-acid-bacteria": {
        "pk": "probiotic",
        "doses_per_day": 1,
        "microbial": {"role": "probiotic", "taxa": ["Lactobacillus"]},
        "targets": [("IGA_MUCOSAL", +1, 0.3), ("SCFA_BUTYRATE", +1, 0.3)],
    },
    "083-honeyberry-cyanidin-3-glucoside": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "microbial": {
            "role": "microbially_activated",
            "taxa": ["Bifidobacterium", "Blautia"],
            "precursor": "anthocyanin",
        },
        "targets": [("OXIDATIVE_DAMAGE", -1, 0.2), ("NRF2", +1, 0.2)],
    },
    "084-hydrogen-water-capsules": {
        "pk": "small_polar",
        "doses_per_day": 2,
        "targets": [("ROS_MITO", -1, 0.2)],
    },
    "085-lycopene": {
        "pk": "lipophilic_vitamin",
        "doses_per_day": 1,
        "targets": [("OXIDATIVE_DAMAGE", -1, 0.3)],
    },
    "086-nmn": {
        "pk": {"class": "small_polar", "half_life_h": 2.0, "bioavailability": 0.3},
        "doses_per_day": 1,
        "targets": [("NAD_POOL", +1, 0.5), ("SIRT1", +1, 0.3)],
    },
    "087-nmn-rapamycin-or-stem-cells-immune-aging-study": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "components": ["086-nmn", "142-rapamycin"],
        "targets": [("NAD_POOL", +1, 0.3), ("MTORC1", -1, 0.3)],
    },
    "088-passiflora-ashwagandha-dandelion": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "components": ["036-ashwagandha"],
        "targets": [("GABA_A", +1, 0.2)],
    },
    "089-pqq": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("PGC1A", +1, 0.3), ("MITOBIOGENESIS", +1, 0.3)],
    },
    "090-pycnogenol-pine-bark": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("NFKB", -1, 0.25), ("OXIDATIVE_DAMAGE", -1, 0.25)],
    },
    "091-urolithin-a": {
        "pk": {"class": "polyphenol", "half_life_h": 16.0, "bioavailability": 0.1},
        "doses_per_day": 1,
        "microbial": {
            "role": "microbial_metabolite",
            "taxa": ["Gordonibacter", "Ellagibacter"],
            "precursor": "ellagitannin",
        },
        "targets": [("MITOPHAGY", +1, 0.4), ("MUSCLE_PROTEIN_SYNTHESIS", +1, 0.2)],
    },
    "092-5-ala-5-aminolevulinic-acid": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("ETC_COMPLEX_I", +1, 0.2)],
    },
    "093-arginine": {
        "pk": "amino_acid",
        "doses_per_day": 2,
        "targets": [("MUSCLE_PROTEIN_SYNTHESIS", +1, 0.2)],
    },
    "094-bilberry-blueberry-aronia": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "microbial": {
            "role": "microbially_activated",
            "taxa": ["Bifidobacterium", "Blautia"],
            "precursor": "anthocyanin",
        },
        "targets": [("OXIDATIVE_DAMAGE", -1, 0.3), ("COGNITION", +1, 0.2)],
    },
    "095-chlorella": {"pk": "peptide", "doses_per_day": 1, "targets": [("IGA_MUCOSAL", +1, 0.2)]},
    "096-colostrum": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [("IGA_MUCOSAL", +1, 0.4), ("TIGHT_JUNCTION", +1, 0.3)],
    },
    "097-ginkgo": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("COGNITION", +1, 0.3), ("OXIDATIVE_DAMAGE", -1, 0.2)],
    },
    "098-glutathione": {
        "pk": {"class": "small_polar", "half_life_h": 0.2, "bioavailability": 0.02},
        "doses_per_day": 1,
        "targets": [("GSH_POOL", +1, 0.2)],
    },
    "099-goji-polygonatum-cistanche-dendrobium": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("OXIDATIVE_DAMAGE", -1, 0.2)],
    },
    "100-green-tea-pepper-curcumin-lipoic-acid-nac-blend": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "components": [
            "057-curcumin-alone",
            "149-alpha-lipoic-acid-human-capsules",
            "022-n-acetylcysteine",
            "154-green-tea-extract-egcg-capsules",
        ],
        "microbial": {
            "role": "absorption_modifier",
            "modifies": "UGT_GLUCURONIDATION",
            "factor": 2.0,
        },
        "targets": [
            ("NFKB", -1, 0.3),
            ("OXIDATIVE_DAMAGE", -1, 0.3),
            ("UGT_GLUCURONIDATION", -1, 0.4),
        ],
    },
    "101-gynostemma-schisandra-epimedium-and-similar-tonics": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("AMPK", +1, 0.2)],
    },
    "102-horse-or-pig-placenta": {"pk": "peptide", "doses_per_day": 1, "targets": []},
    "103-medicinal-mushrooms-reishi-cordyceps-turkey-tail-p": {
        "pk": "gut_local",
        "doses_per_day": 1,
        "microbial": {
            "role": "prebiotic",
            "feeds": ["Bifidobacterium", "Faecalibacterium"],
            "produces": ["SCFA_BUTYRATE"],
        },
        "targets": [("IGA_MUCOSAL", +1, 0.3), ("SCFA_BUTYRATE", +1, 0.3)],
    },
    "104-msm": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("JOINT_PAIN", -1, 0.3), ("CYSTEINE_POOL", +1, 0.2)],
    },
    "105-multivitamin": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("OXIDATIVE_DAMAGE", -1, 0.2)],
    },
    "106-mushroom-beta-glucan-colostrum": {
        "pk": "gut_local",
        "doses_per_day": 1,
        "components": ["103-medicinal-mushrooms-reishi-cordyceps-turkey-tail-p", "096-colostrum"],
        "targets": [("IGA_MUCOSAL", +1, 0.3)],
    },
    "107-nicotinamide-riboside-nr": {
        "pk": {"class": "small_polar", "half_life_h": 2.5, "bioavailability": 0.3},
        "doses_per_day": 1,
        "targets": [("NAD_POOL", +1, 0.5), ("SIRT1", +1, 0.3), ("SIRT3", +1, 0.25)],
    },
    "108-perilla-oil": {
        "pk": "fatty_acid",
        "doses_per_day": 1,
        "targets": [("MEMBRANE_PUFA", +1, 0.3)],
    },
    "109-propolis": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "microbial": {"role": "antimicrobial", "suppresses": ["Escherichia"]},
        "targets": [("NFKB", -1, 0.2)],
    },
    "110-pterostilbene": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("SIRT1", +1, 0.3), ("NFKB", -1, 0.25)],
    },
    "111-resveratrol": {
        "pk": {"class": "polyphenol", "half_life_h": 2.0, "bioavailability": 0.01},
        "doses_per_day": 1,
        "microbial": {
            "role": "microbially_activated",
            "taxa": ["Slackia", "Eggerthella"],
            "precursor": "resveratrol",
            "metabolite": "dihydroresveratrol",
        },
        "targets": [("SIRT1", +1, 0.3), ("AMPK", +1, 0.3), ("NFKB", -1, 0.3), ("SULT", -1, 0.2)],
    },
    "112-rhodiola": {"pk": "polyphenol", "doses_per_day": 1, "targets": [("AMPK", +1, 0.2)]},
    "113-royal-jelly": {"pk": "peptide", "doses_per_day": 1, "targets": []},
    "114-sesamin": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("OXIDATIVE_DAMAGE", -1, 0.2)],
    },
    "115-theanine": {
        "pk": {"class": "amino_acid", "half_life_h": 1.2, "bioavailability": 0.6},
        "doses_per_day": 1,
        "targets": [("GABA_A", +1, 0.3)],
    },
    "119-direct-nad-products": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("NAD_POOL", +1, 0.15)],
    },
    "121-ferulic-acid": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("NRF2", +1, 0.25), ("OXIDATIVE_DAMAGE", -1, 0.25)],
    },
    "122-gaba": {"pk": "amino_acid", "doses_per_day": 1, "targets": [("GABA_A", +1, 0.3)]},
    "127-red-earthworm-powder-lumbrokinase": {"pk": "peptide", "doses_per_day": 1, "targets": []},
    "129-shilajit": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("ETC_ELECTRON_CARRIER", +1, 0.2)],
    },
    "134-acetyl-l-carnitine-alone": {
        "pk": {"class": "amino_acid", "half_life_h": 4.0, "bioavailability": 0.1},
        "doses_per_day": 2,
        "targets": [("CPT1_FAO", +1, 0.5), ("CHOLINERGIC", +1, 0.3), ("BRAIN_ENERGY", +1, 0.3)],
    },
    "135-flaxseed-plant-omega-3-ala": {
        "pk": "fatty_acid",
        "doses_per_day": 1,
        "targets": [("MEMBRANE_PUFA", +1, 0.3)],
    },
    "136-fortetropin-egg-yolk": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [("MYOSTATIN", -1, 0.4), ("MUSCLE_MASS", +1, 0.3)],
    },
    "137-glucosamine-chondroitin": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("CARTILAGE_COLLAGEN_II", +1, 0.2), ("JOINT_PAIN", -1, 0.25)],
    },
    "139-tryptophan": {"pk": "amino_acid", "doses_per_day": 1, "targets": [("SEROTONIN", +1, 0.5)]},
    "140-loy-002-loyal": {
        "pk": "drug",
        "doses_per_day": 1,
        "targets": [("IGF1", -1, 0.4), ("INSULIN_SIGNALING", -1, 0.3), ("LIFESPAN", +1, 0.2)],
    },
    "141-metformin-acarbose-sglt2-inhibitors": {
        "pk": {"class": "drug", "half_life_h": 2.5, "bioavailability": 0.5},
        "doses_per_day": 2,
        "microbial": {"role": "microbiome_shaper", "taxa": ["Akkermansia", "Escherichia"]},
        "targets": [
            ("AMPK", +1, 0.6),
            ("INSULIN_SIGNALING", -1, 0.5),
            ("MTORC1", -1, 0.4),
            ("ETC_COMPLEX_I", -1, 0.5),
            ("ADIPOSITY", -1, 0.3),
        ],
    },
    "142-rapamycin": {
        "pk": {"class": "drug", "half_life_h": 48.0, "bioavailability": 0.15},
        "doses_per_day": 0.14,
        "targets": [
            ("MTORC1", -1, 0.9),
            ("AUTOPHAGY", +1, 0.7),
            ("MUSCLE_PROTEIN_SYNTHESIS", -1, 0.4),
            ("LIFESPAN", +1, 0.5),
            ("SENESCENT_BURDEN", -1, 0.3),
        ],
    },
    "143-methylene-blue": {
        "pk": {"class": "drug", "half_life_h": 14.0, "bioavailability": 0.7},
        "doses_per_day": 1,
        "targets": [
            ("ETC_ELECTRON_CARRIER", +1, 0.4),
            ("ROS_MITO", -1, 0.3),
            ("BRAIN_ENERGY", +1, 0.3),
        ],
    },
    "144-dhea": {"pk": "drug", "doses_per_day": 1, "targets": [("IGF1", +1, 0.2)]},
    "146-injectable-peptides-epitalon-bpc-157-thymosin-and": {
        "pk": "peptide",
        "doses_per_day": 1,
        "targets": [],
    },
    "148-5-htp-griffonia": {
        "pk": "small_polar",
        "doses_per_day": 1,
        "targets": [("SEROTONIN", +1, 0.5)],
    },
    "149-alpha-lipoic-acid-human-capsules": {
        "pk": {"class": "small_polar", "half_life_h": 0.5, "bioavailability": 0.3},
        "doses_per_day": 1,
        "targets": [
            ("ETC_COMPLEX_I", +1, 0.4),
            ("GSH_POOL", +1, 0.4),
            ("NRF2", +1, 0.4),
            ("AMPK", +1, 0.3),
            ("ROS_MITO", -1, 0.4),
        ],
    },
    "154-green-tea-extract-egcg-capsules": {
        "pk": {"class": "polyphenol", "half_life_h": 3.0, "bioavailability": 0.02},
        "doses_per_day": 1,
        "targets": [
            ("NFKB", -1, 0.3),
            ("NRF2", +1, 0.3),
            ("LIVER_OXIDATIVE_STRESS", +1, 0.5),
            ("UGT_GLUCURONIDATION", -1, 0.3),
        ],
    },
    "155-high-dose-vitamin-d-human-5-000-50-000-iu-pills": {
        "pk": "lipophilic_vitamin",
        "doses_per_day": 1,
        "targets": [("KIDNEY_PHOSPHATE_LOAD", +1, 0.7)],
    },
    "158-raw-garlic-onion-chive-leek": {
        "pk": "polyphenol",
        "doses_per_day": 1,
        "targets": [("OXIDATIVE_DAMAGE", +1, 0.6)],
    },
}

# Keyword -> (node, sign, confidence) used only where curation is absent. Deliberately weak.
LEXICON: list[tuple[str, str, int, float]] = [
    ("antioxidant", "OXIDATIVE_DAMAGE", -1, 0.2),
    ("oxidative", "OXIDATIVE_DAMAGE", -1, 0.2),
    ("free radical", "ROS_MITO", -1, 0.2),
    ("mitochondri", "ETC_COMPLEX_I", +1, 0.2),
    ("nad", "NAD_POOL", +1, 0.2),
    ("sirtuin", "SIRT1", +1, 0.2),
    ("ampk", "AMPK", +1, 0.3),
    ("mtor", "MTORC1", -1, 0.3),
    ("autophagy", "AUTOPHAGY", +1, 0.3),
    ("senescen", "SENESCENT_BURDEN", -1, 0.2),
    ("inflamm", "NFKB", -1, 0.2),
    ("nf-kb", "NFKB", -1, 0.3),
    ("cox-2", "PTGS2_COX2", -1, 0.3),
    ("cartilage", "CARTILAGE_COLLAGEN_II", +1, 0.2),
    ("joint", "JOINT_PAIN", -1, 0.2),
    ("cognit", "COGNITION", +1, 0.2),
    ("memory", "COGNITION", +1, 0.2),
    ("muscle", "MUSCLE_MASS", +1, 0.2),
    ("gut", "SCFA_BUTYRATE", +1, 0.15),
    ("microbio", "SCFA_BUTYRATE", +1, 0.15),
    ("probiotic", "IGA_MUCOSAL", +1, 0.15),
    ("prebiotic", "SCFA_BUTYRATE", +1, 0.2),
    ("immune", "IGA_MUCOSAL", +1, 0.15),
    ("glutathione", "GSH_POOL", +1, 0.3),
    ("omega-3", "MEMBRANE_PUFA", +1, 0.3),
    ("ketone", "KETONE_BHB", +1, 0.3),
    ("insulin", "INSULIN_SIGNALING", -1, 0.2),
    ("weight", "ADIPOSITY", -1, 0.2),
    ("telomer", "TELOMERE", +1, 0.2),
    ("liver", "LIVER_OXIDATIVE_STRESS", -1, 0.2),
    ("kidney", "KIDNEY_PHOSPHATE_LOAD", -1, 0.2),
    ("amyloid", "AMYLOID_BURDEN", -1, 0.2),
    ("sleep", "MTNR1A", +1, 0.2),
]


def _signed_reach(graph: dict, depth: int = 1, floor: float = 0.3) -> dict[str, dict[str, int]]:
    """Net sign of the strongest path of at most ``depth`` hops between nodes.

    One hop is deliberate. Pruning along longer chains would strip real direct actions:
    alpha-lipoic acid activates AMPK and also scavenges radicals, and AMPK reaches the
    radical nodes eventually, but the two are separate actions and the annotation should
    keep both.
    """
    outgoing: dict[str, list[tuple[str, int, float]]] = {}
    for edge in graph["edges"]:
        outgoing.setdefault(edge["source"], []).append(
            (edge["target"], int(edge["sign"]), float(edge["confidence"]))
        )
    reach: dict[str, dict[str, int]] = {}
    for start in {node["id"] for node in graph["nodes"]}:
        best: dict[str, tuple[float, int]] = {}
        frontier = [(start, 1, 1.0, 0)]
        while frontier:
            node, sign, weight, hops = frontier.pop()
            if hops >= depth:
                continue
            for target, edge_sign, confidence in outgoing.get(node, ()):
                if target == start:
                    continue
                next_weight = weight * confidence
                if next_weight < floor:
                    continue
                next_sign = sign * edge_sign
                if target not in best or next_weight > best[target][0]:
                    best[target] = (next_weight, next_sign)
                    frontier.append((target, next_sign, next_weight, hops + 1))
        reach[start] = {target: sign for target, (_weight, sign) in best.items()}
    return reach


def _prune_downstream(graph: dict) -> list[str]:
    """Drop annotations that the graph already derives from a more upstream annotation.

    Annotating both a cause and its effect counts one mechanism twice, and in a saturating
    network double counting looks like redundancy between agents that in fact act at
    different points. The rule is to keep the most upstream annotation: a target is dropped
    when another target of the same agent reaches it by a short path whose net sign matches.
    """
    reach = _signed_reach(graph)
    dropped: list[str] = []
    for agent_id, annotation in A.items():
        targets = list(annotation.get("targets", []))
        keep = []
        for node, sign, confidence in targets:
            derived = any(
                other != node and reach.get(other, {}).get(node) == sign
                for other, _other_sign, _other_confidence in targets
            )
            if derived:
                dropped.append(f"{agent_id}:{node}")
            else:
                keep.append((node, sign, confidence))
        annotation["targets"] = keep
    return dropped


def main() -> None:
    """Run the script."""
    graph = json.loads((OUT.parent / "mechanism_graph.json").read_text(encoding="utf-8"))
    nodes = {node["id"] for node in graph["nodes"]}
    unknown = sorted({t[0] for ann in A.values() for t in ann.get("targets", [])} - nodes)
    unknown += sorted({node for _, node, _, _ in LEXICON} - nodes)
    if unknown:
        raise SystemExit(f"annotations reference unknown nodes: {unknown}")
    dropped = _prune_downstream(graph)
    payload = {
        "schema_version": 1,
        "provenance": PROVENANCE | {"pruned_downstream_annotations": dropped},
        "pk_classes": PK_CLASSES,
        "lexicon": [
            {"keyword": kw, "node": node, "sign": sign, "confidence": conf}
            for kw, node, sign, conf in LEXICON
        ],
        "agents": {
            agent_id: {
                "pk": ann["pk"],
                "doses_per_day": ann["doses_per_day"],
                "components": ann.get("components", []),
                "microbial": ann.get("microbial"),
                "targets": [
                    {"node": node, "sign": sign, "confidence": conf}
                    for node, sign, conf in ann.get("targets", [])
                ],
            }
            for agent_id, ann in sorted(A.items())
        },
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    curated_targets = sum(len(ann.get("targets", [])) for ann in A.values())
    print(
        f"wrote {OUT} agents={len(A)} curated_target_links={curated_targets} pruned={len(dropped)}"
    )


if __name__ == "__main__":
    main()
