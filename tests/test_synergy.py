"""Tests for the combination-synergy model."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rejuvenatekit.synergy import (
    ITP_BENCHMARK,
    MechanismNetwork,
    MicrobialLayer,
    Regimen,
    SynergyModel,
    calibrate_gain,
    engagement_factor,
    exposure_spectrum,
    known_combination_pairs,
    load_agents,
    node_effect_signal,
    rank_correlation,
    recovery_auc,
    temporal_overlap,
    timescale_separation,
)
from rejuvenatekit.synergy.evaluation import _auc

# A 22-entry fixture subset ships with the tests so they run anywhere; the full catalog is
# used instead when it is mounted, which is how the published scan was produced.
FIXTURE_CATALOG = Path(__file__).parent / "data/synergy_catalog"
FULL_CATALOG = Path("/mnt/project-files/supplement-evidence")
CATALOG = FULL_CATALOG if (FULL_CATALOG / "entries.json").exists() else FIXTURE_CATALOG
requires_catalog = pytest.mark.skipif(
    not (CATALOG / "entries.json").exists(), reason="no catalog available"
)


# ----- layer 1: signal processing -------------------------------------------------------
def test_exposure_spectrum_is_mean_normalised() -> None:
    spectrum = exposure_spectrum(Regimen(2.0, 4.0, 0.5, 0.4))
    assert spectrum.coefficients[0] == pytest.approx(1.0)
    assert spectrum.signal().mean() == pytest.approx(1.0, abs=1e-6)
    assert spectrum.period_h == pytest.approx(12.0)


def test_slow_nodes_see_only_the_mean() -> None:
    """A node slower than the dosing interval cannot resolve the dose ripple."""
    spectrum = exposure_spectrum(Regimen(1.0, 2.0, 0.5, 0.2))
    fast = node_effect_signal(spectrum, 0.1)
    slow = node_effect_signal(spectrum, 60.0)
    fast_ripple = float(np.ptp(fast) / fast.mean())
    slow_ripple = float(np.ptp(slow) / slow.mean())
    assert fast_ripple > 1.0
    assert slow_ripple < 0.01
    assert engagement_factor(slow) == pytest.approx(1.0, abs=1e-3)
    assert engagement_factor(fast) < engagement_factor(slow)


def test_overlap_and_separation_bounds() -> None:
    spectrum = exposure_spectrum(Regimen(1.0, 3.0, 0.5, 0.3))
    signal = node_effect_signal(spectrum, 0.2)
    assert temporal_overlap(signal, signal) == pytest.approx(1.0)
    assert temporal_overlap(signal, signal, phase_shift=128) < 1.0
    assert timescale_separation([1.0], [1.0]) == pytest.approx(0.0)
    assert 0.0 < timescale_separation([0.2], [100.0]) < 1.0
    assert timescale_separation([], [1.0]) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "doses_per_day": 0.0,
            "half_life_h": 1.0,
            "absorption_half_life_h": 1.0,
            "bioavailability": 0.5,
        },
        {
            "doses_per_day": 1.0,
            "half_life_h": 0.0,
            "absorption_half_life_h": 1.0,
            "bioavailability": 0.5,
        },
        {
            "doses_per_day": 1.0,
            "half_life_h": 1.0,
            "absorption_half_life_h": 1.0,
            "bioavailability": 0.0,
        },
    ],
)
def test_regimen_rejects_impossible_parameters(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Regimen(**kwargs)


def test_equal_rate_constants_do_not_divide_by_zero() -> None:
    spectrum = exposure_spectrum(Regimen(1.0, 2.0, 2.0, 0.5))
    assert np.all(np.isfinite(spectrum.coefficients))


# ----- layer 2: the mechanism network ---------------------------------------------------
def _drive(network: MechanismNetwork, values: dict[str, float]) -> np.ndarray:
    vector = np.zeros(network.size)
    for node, value in values.items():
        vector[network.index[node]] += value
    return vector


def _departure(network, sampled, first, second, gain=1.0, node=None) -> float:
    def benefit(values: dict[str, float]) -> float:
        state = network.simulate(sampled, _drive(network, values), gain=gain)
        if node is not None:
            return float(state[0, network.index[node]])
        return float(network.benefit(sampled, state)[0])

    both = {node: first.get(node, 0.0) + second.get(node, 0.0) for node in set(first) | set(second)}
    return benefit(both) - benefit(first) - benefit(second)


def test_graph_loads_and_outcome_polarity_is_signed_correctly() -> None:
    network = MechanismNetwork.load()
    sampled = network.sample(1)
    polarity = dict(zip(network.node_ids, sampled.polarity[0], strict=True))
    assert polarity["LIFESPAN"] == pytest.approx(1.0)
    assert polarity["ADIPOSITY"] < 0  # more fat is worse, through two routes
    assert polarity["AUTOPHAGY"] > 0
    assert polarity["MTORC1"] < 0
    assert polarity["GSH_POOL"] > 0


def test_substrate_gate_makes_two_substrates_supra_additive() -> None:
    network = MechanismNetwork.load()
    sampled = network.sample(1)
    cysteine = {"CYSTEINE_POOL": 0.8}
    glycine = {"GLYCINE_POOL": 0.8}
    # The claim belongs at the gated node, which is where the gate acts. Downstream of it
    # the two substrates share every saturating node on the way to the outcome basket, and
    # since the feedback loops were added the inflammation subsystem amplifies enough that
    # at gain 1, far above the calibrated 0.48, that shared saturation outweighs the gate.
    assert _departure(network, sampled, cysteine, glycine, node="GSH_POOL") > 0.05
    assert _departure(network, sampled, cysteine, glycine, gain=0.48) > 0.0
    # two doses of the same substrate share one saturating response
    assert _departure(network, sampled, cysteine, cysteine, node="GSH_POOL") < 0.0


def test_lower_gain_moves_predictions_towards_additivity() -> None:
    network = MechanismNetwork.load()
    sampled = network.sample(1)
    shared = {"MTORC1": -0.9}
    strong = abs(_departure(network, sampled, shared, shared, gain=1.0))
    weak = abs(_departure(network, sampled, shared, shared, gain=0.2))
    assert weak < strong


def test_sampling_is_reproducible_and_bounded() -> None:
    network = MechanismNetwork.load()
    first = network.sample(16, np.random.default_rng(7))
    second = network.sample(16, np.random.default_rng(7))
    assert np.allclose(first.weights, second.weights)
    assert np.all(np.abs(first.weights) <= 1.0)
    state = network.simulate(first, _drive(network, {"AMPK": 0.6}))
    assert np.all(np.abs(state) <= 1.0)


def test_reachable_respects_depth_and_floor() -> None:
    network = MechanismNetwork.load()
    near = network.reachable(["ETC_ELECTRON_CARRIER"], depth=1)
    assert "ETC_COMPLEX_I" in near
    assert "BRAIN_ENERGY" not in near
    assert "BRAIN_ENERGY" in network.reachable(["ETC_ELECTRON_CARRIER"], depth=2)


# ----- layer 3: microbiology ------------------------------------------------------------
@requires_catalog
def test_microbial_interaction_classes() -> None:
    agents = load_agents(CATALOG / "entries.json", CATALOG / "data")
    layer = MicrobialLayer.load()
    cases = {
        ("047-scfos-yeast-postbiotic", "062-bifidobacterium-lactis-cect-8145"): "synbiotic",
        ("069-berberine", "066-akkermansia-pasteurized"): "antimicrobial_conflict",
        ("094-bilberry-blueberry-aronia", "091-urolithin-a"): "precursor_redundancy",
        (
            "007-mct-diet-with-about-5-5-or-oil",
            "039-coq10-ubiquinone-or-ubiquinol",
        ): "first_pass_rescue",
        ("050-creatine", "027-taurine"): "none",
    }
    for (first, second), expected in cases.items():
        assert layer.interaction(agents[first], agents[second]).interaction_class == expected
        # classification does not depend on the order the pair is given in
        assert layer.interaction(agents[second], agents[first]).interaction_class == expected


# ----- catalog ---------------------------------------------------------------------------
@requires_catalog
def test_catalog_loads_with_exclusions_and_pruned_annotations() -> None:
    agents = load_agents(CATALOG / "entries.json", CATALOG / "data")
    assert len(agents) >= 22
    toxic = [a for a in agents.values() if a.category == "Toxic to dogs"]
    assert toxic and all(a.excluded_reason is not None for a in toxic)
    assert all(not a.usable for a in agents.values() if a.excluded_reason)
    # glutathione synthesis is reached through its substrates, so the substrate agents must
    # not also be annotated against the pool itself
    nac = {link.node for link in agents["022-n-acetylcysteine"].targets}
    assert "CYSTEINE_POOL" in nac and "GSH_POOL" not in nac


def test_annotation_file_only_references_known_nodes() -> None:
    directory = Path(__file__).resolve().parents[1] / "src/rejuvenatekit/synergy/knowledge"
    graph = json.loads((directory / "mechanism_graph.json").read_text(encoding="utf-8"))
    annotations = json.loads((directory / "agent_annotations.json").read_text(encoding="utf-8"))
    microbes = json.loads((directory / "microbial_graph.json").read_text(encoding="utf-8"))
    nodes = {node["id"] for node in graph["nodes"]}
    for agent in annotations["agents"].values():
        assert {link["node"] for link in agent["targets"]} <= nodes
    assert {rule["node"] for rule in annotations["lexicon"]} <= nodes
    assert {edge["host_node"] for edge in microbes["metabolite_edges"]} <= nodes
    taxa = {taxon["id"] for taxon in microbes["taxa"]}
    assert {edge["taxon"] for edge in microbes["substrate_edges"]} <= taxa


# ----- scoring and validation --------------------------------------------------------------
@requires_catalog
def test_known_motifs_get_the_expected_sign() -> None:
    agents = load_agents(CATALOG / "entries.json", CATALOG / "data")
    model = SynergyModel(agents, draws=1, gain=0.48)
    glynac = model.predict("022-n-acetylcysteine", "052-glycine")
    assert glynac.ratio_median > 0.1
    assert glynac.interaction_type == "substrate complementarity"
    assert "GSH_POOL" in glynac.gated_nodes
    same_oil = model.predict("004-omega-3-epa-dha-fish-oil", "005-algal-dha-epa-oil")
    assert same_oil.ratio_median < 0
    assert "MEMBRANE_PUFA" in same_oil.shared_nodes


@requires_catalog
def test_monte_carlo_predictions_carry_an_interval() -> None:
    agents = load_agents(CATALOG / "entries.json", CATALOG / "data")
    model = SynergyModel(agents, draws=64, seed=11, gain=0.48)
    prediction = model.predict("022-n-acetylcysteine", "052-glycine")
    assert prediction.departure_low < prediction.departure_median < prediction.departure_high
    assert 0.0 <= prediction.probability_synergy <= 1.0
    repeat = SynergyModel(agents, draws=64, seed=11, gain=0.48).predict(
        "022-n-acetylcysteine", "052-glycine"
    )
    assert repeat.departure_median == pytest.approx(prediction.departure_median)


def test_auc_matches_a_hand_computed_example() -> None:
    assert _auc([0.9, 0.8, 0.2, 0.1], [1, 0, 1, 0]) == pytest.approx(0.75)
    assert _auc([1.0, 1.0], [1, 0]) == pytest.approx(0.5)
    assert math.isnan(_auc([1.0, 2.0], [0, 0]))


def test_calibrate_gain_inverts_a_monotone_response() -> None:
    gain = calibrate_gain(lambda value: -0.25 * value, target_ratio=-0.1, tolerance=1e-4)
    assert gain == pytest.approx(0.4, abs=0.01)


def test_rank_correlation_endpoints() -> None:
    assert rank_correlation([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert rank_correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


@requires_catalog
def test_recovery_runs_on_the_real_catalog() -> None:
    agents = load_agents(CATALOG / "entries.json", CATALOG / "data")
    model = SynergyModel(agents, draws=1, gain=0.48)
    subset = [
        "022-n-acetylcysteine",
        "052-glycine",
        "049-collagen-peptides",
        "050-creatine",
        "004-omega-3-epa-dha-fish-oil",
        "039-coq10-ubiquinone-or-ubiquinol",
        "055-boswellia-alone",
        "019-undenatured-type-ii-collagen-uc-ii",
    ]
    predictions = model.rank(subset)
    assert len(predictions) == len(subset) * (len(subset) - 1) // 2
    assert predictions == sorted(predictions, key=lambda p: p.ratio_median, reverse=True)
    pairs = [(p.first_id, p.second_id) for p in predictions]
    positives = known_combination_pairs(agents, pairs)
    assert ("019-undenatured-type-ii-collagen-uc-ii", "055-boswellia-alone") in {
        tuple(sorted(pair)) for pair in positives
    }
    result = recovery_auc(predictions, positives, permutations=10)
    assert 0.0 <= result.auc <= 1.0
    assert result.positives == len(positives)


def test_structural_sampling_drops_low_confidence_edges() -> None:
    """Sampling existence, not just size, must sometimes remove an edge entirely."""
    network = MechanismNetwork.load()
    sampled = network.sample(200, np.random.default_rng(3))
    mask = network.confidence > 0
    kept = (np.abs(sampled.weights) > 0)[:, mask]
    rate = kept.mean(axis=0)
    expected = network.confidence[mask]
    assert np.all(rate < 1.0)
    assert np.corrcoef(rate, expected)[0, 1] > 0.8


@requires_catalog
def test_full_rank_and_report_fields_on_the_fixture_catalog() -> None:
    """Exercise the whole pipeline the scan script runs, on the shipped fixture."""
    agents = load_agents(FIXTURE_CATALOG / "entries.json", FIXTURE_CATALOG / "data")
    model = SynergyModel(agents, draws=1, gain=0.48)
    predictions = model.rank()
    assert predictions
    assert all(p.first_id < p.second_id for p in predictions)
    assert {p.interaction_type for p in predictions} >= {"additive"}
    best = predictions[0]
    assert best.rationale
    assert best.hallmarks_covered >= 1
    assert -1.0 <= best.timescale_separation <= 1.0
    assert best.priority >= 0.0
    # every scorable agent gets a drive and an engagement diagnostic
    for agent_id in {p.first_id for p in predictions}:
        drive = model.drive_for(agent_id)
        assert drive.drive.shape == (1, model.network.size)
        assert all(0.0 < value <= 1.0 for value in drive.engagement.values())


@requires_catalog
def test_calibration_against_the_itp_benchmark_is_reachable() -> None:
    agents = load_agents(FIXTURE_CATALOG / "entries.json", FIXTURE_CATALOG / "data")
    first, second = ITP_BENCHMARK.pair

    def ratio_for_gain(gain: float) -> float:
        return SynergyModel(agents, draws=1, gain=gain).predict(first, second).ratio_median

    gain = calibrate_gain(ratio_for_gain)
    assert 0.1 < gain < 1.5
    assert ratio_for_gain(gain) == pytest.approx(ITP_BENCHMARK.target_ratio, abs=0.02)
