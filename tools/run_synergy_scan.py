"""Score every pair in the dog anti-aging catalog and write the ranked candidates.

Usage:
    python tools/run_synergy_scan.py --catalog /path/to/supplement-evidence --out /path/to/output
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rejuvenatekit.synergy import (
    ITP_BENCHMARK,
    MechanismNetwork,
    SynergyModel,
    calibrate_gain,
    known_combination_pairs,
    load_agents,
    rank_correlation,
    recovery_auc,
)

FIELDS = [
    "first_id",
    "second_id",
    "first_name",
    "second_name",
    "interaction_type",
    "ratio_median",
    "departure_median",
    "departure_low",
    "departure_high",
    "probability_synergy",
    "benefit_first",
    "benefit_second",
    "benefit_together",
    "evidence_weight",
    "priority",
    "shared_nodes",
    "gated_nodes",
    "hallmarks_covered",
    "timescale_separation",
    "timing_sensitivity",
    "microbial_class",
    "already_combined",
    "rationale",
]


def _row(prediction) -> dict[str, object]:
    record = asdict(prediction)
    record["priority"] = prediction.priority
    record["shared_nodes"] = " ".join(prediction.shared_nodes)
    record["gated_nodes"] = " ".join(prediction.gated_nodes)
    record.pop("microbial_note", None)
    return {field: record[field] for field in FIELDS}


def main() -> None:
    """Run the script."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument(
        "--detailed", type=int, default=400, help="pairs re-scored with uncertainty"
    )
    parser.add_argument("--seed", type=int, default=20261223)
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    agents = load_agents(arguments.catalog / "entries.json", arguments.catalog / "data")
    network = MechanismNetwork.load()
    usable = [a for a, record in sorted(agents.items()) if record.usable and not record.is_blend]
    print(
        f"agents={len(agents)} scorable={len(usable)} pairs={len(usable) * (len(usable) - 1) // 2}"
    )

    # 1. calibrate the single free parameter against the ITP combination benchmark
    first, second = ITP_BENCHMARK.pair

    def ratio_for_gain(gain: float) -> float:
        probe = SynergyModel(agents, network=network, draws=1, gain=gain)
        return probe.predict(first, second).ratio_median

    gain = calibrate_gain(ratio_for_gain)
    target = ITP_BENCHMARK.target_ratio
    print(
        f"calibrated gain={gain:.4f} (ITP target ratio {target:+.3f}, "
        f"achieved {ratio_for_gain(gain):+.3f})"
    )

    # 2. point estimates for every pair, at the calibrated gain and at gain 1
    started = time.time()
    point = SynergyModel(agents, network=network, draws=1, gain=gain)
    predictions = point.rank(usable)
    uncalibrated = SynergyModel(agents, network=network, draws=1, gain=1.0)
    order = [(p.first_id, p.second_id) for p in predictions]
    spearman = rank_correlation(
        [p.ratio_median for p in predictions],
        [uncalibrated.predict(a, b).ratio_median for a, b in order],
    )
    print(
        f"scored {len(predictions)} pairs in {time.time() - started:.1f}s; "
        f"rank correlation with the uncalibrated model {spearman:.3f}"
    )

    # 3. uncertainty for the pairs that matter: the extremes plus a random sample
    rng = np.random.default_rng(arguments.seed)
    half = arguments.detailed // 2
    chosen = order[:half] + order[-half // 2 :]
    sample_index = rng.choice(len(order), size=min(half // 2, len(order)), replace=False)
    chosen += [order[int(position)] for position in sample_index]
    chosen = list(dict.fromkeys(chosen))
    started = time.time()
    monte_carlo = SynergyModel(
        agents, network=network, draws=arguments.draws, seed=arguments.seed, gain=gain
    )
    detailed = [monte_carlo.predict(a, b) for a, b in chosen]
    detailed.sort(key=lambda prediction: prediction.ratio_median, reverse=True)
    print(
        f"re-scored {len(detailed)} pairs with {arguments.draws} draws "
        f"in {time.time() - started:.1f}s"
    )

    # 4. validation
    positives = known_combination_pairs(agents, order)
    recovery = recovery_auc(predictions, positives)
    ablations: dict[str, dict[str, float]] = {}
    for name, mutate in (
        ("no_substrate_gates", lambda model: _disable_gates(model)),
        ("no_microbial_layer", lambda model: _disable_microbes(model)),
    ):
        variant = SynergyModel(agents, network=network, draws=1, gain=gain)
        mutate(variant)
        variant_predictions = variant.rank(usable)
        variant_recovery = recovery_auc(variant_predictions, positives, permutations=50)
        ablations[name] = {"auc": variant_recovery.auc}
    print(
        f"recovery AUC={recovery.auc:.3f} null={recovery.null_mean:.3f} "
        f"[{recovery.null_low:.3f}, {recovery.null_high:.3f}] on {recovery.positives} known pairs"
    )

    # 5. write outputs
    with (arguments.out / "pair_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(_row(prediction))
    with (arguments.out / "pair_predictions_uncertainty.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for prediction in detailed:
            writer.writerow(_row(prediction))
    report = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "agents_total": len(agents),
        "agents_scored": len(usable),
        "pairs_scored": len(predictions),
        "calibrated_gain": gain,
        "itp_benchmark": asdict(ITP_BENCHMARK),
        "itp_target_ratio": target,
        "itp_achieved_ratio": ratio_for_gain(gain),
        "rank_correlation_with_uncalibrated": spearman,
        "monte_carlo_draws": arguments.draws,
        "recovery": asdict(recovery),
        "ablations": ablations,
        "interaction_type_counts": _counts(predictions),
        "regimen_limited": _regimen_limited(point, usable),
    }
    (arguments.out / "synergy_report.json").write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8"
    )
    print(f"wrote {arguments.out}")


def _disable_gates(model: SynergyModel) -> None:
    model.sampled.gate_strength[:] = 0.0


def _disable_microbes(model: SynergyModel) -> None:
    for agent in model.agents.values():
        object.__setattr__(agent, "microbial", None)
    model.microbial.modifiers.clear()
    model.microbial.agent_substrates.clear()
    model._drives.clear()
    model._benefit.clear()


def _counts(predictions) -> dict[str, int]:
    counts: dict[str, int] = {}
    for prediction in predictions:
        counts[prediction.interaction_type] = counts.get(prediction.interaction_type, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def _regimen_limited(model: SynergyModel, agent_ids: list[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for agent_id in agent_ids:
        drive = model.drive_for(agent_id)
        limited = drive.regimen_limited_nodes
        if limited:
            rows.append(
                {
                    "agent_id": agent_id,
                    "name": model.agents[agent_id].name,
                    "doses_per_day": model.agents[agent_id].doses_per_day,
                    "half_life_h": model.agents[agent_id].half_life_h,
                    "under_covered_nodes": list(limited),
                    "worst_engagement": min(drive.engagement[node] for node in limited),
                }
            )
    rows.sort(key=lambda row: row["worst_engagement"])
    return rows


if __name__ == "__main__":
    main()
