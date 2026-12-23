"""Load catalog entries and their curated annotations into agent records."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"

# Catalog grade -> weight on how much a dog owner should believe the single-agent claim.
GRADE_WEIGHT: dict[str, float] = {"A": 1.0, "B": 0.75, "C": 0.55, "D": 0.35, "E": 0.15, "N": 0.0}

EXCLUDED_CALLS = {"8 Avoid"}
EXCLUDED_CATEGORIES = {"Toxic to dogs"}

__all__ = ["GRADE_WEIGHT", "AgentRecord", "TargetLink", "load_agents"]


@dataclass(frozen=True)
class TargetLink:
    """One annotated action of an agent on a mechanism node."""

    node: str
    sign: int
    confidence: float
    curated: bool


@dataclass(frozen=True)
class AgentRecord:
    """One catalog entry with everything the synergy model needs."""

    agent_id: str
    name: str
    category: str
    grade: str
    call: str
    targets: tuple[TargetLink, ...]
    doses_per_day: float
    half_life_h: float
    half_life_gsd: float
    absorption_half_life_h: float
    bioavailability: float
    pk_class: str
    components: tuple[str, ...] = ()
    microbial: dict[str, Any] | None = None
    excluded_reason: str | None = None
    annotated: bool = True
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def evidence_weight(self) -> float:
        """Weight on the single-agent claim, from the catalog grade."""
        return GRADE_WEIGHT.get(self.grade, 0.3)

    @property
    def is_blend(self) -> bool:
        """Whether this entry is a blend or a tested combination of other entries."""
        return bool(self.components)

    @property
    def usable(self) -> bool:
        """Whether the entry can take part in a predicted pair."""
        return self.excluded_reason is None and bool(self.targets)


def _resolve_pk(spec: object, pk_classes: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    if isinstance(spec, str):
        return spec, dict(pk_classes[spec])
    assert isinstance(spec, dict)
    class_name = str(spec.get("class", "small_polar"))
    merged = dict(pk_classes[class_name])
    merged.update({key: value for key, value in spec.items() if key != "class"})
    return class_name, merged


def load_agents(
    entries_path: Path,
    evidence_dir: Path | None = None,
    annotations_path: Path | None = None,
) -> dict[str, AgentRecord]:
    """Build agent records from the catalog entries plus curated annotations.

    ``entries_path`` is the catalog's ``entries.json``. ``evidence_dir`` is the directory of
    per-entry evidence files; when given, the grade and call recorded by the evidence run
    override the draft cells in ``entries.json``, and the mechanism text there feeds the
    keyword fallback for entries without curated annotations.
    """
    annotations = json.loads(
        (annotations_path or KNOWLEDGE_DIR / "agent_annotations.json").read_text(encoding="utf-8")
    )
    pk_classes = annotations["pk_classes"]
    lexicon = annotations["lexicon"]
    curated = annotations["agents"]

    entries = json.loads(Path(entries_path).read_text(encoding="utf-8"))
    evidence: dict[str, dict[str, Any]] = {}
    if evidence_dir is not None:
        for path in sorted(Path(evidence_dir).glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "id" in payload:
                evidence[str(payload["id"])] = payload

    records: dict[str, AgentRecord] = {}
    for entry in entries:
        agent_id = str(entry["id"])
        found = evidence.get(agent_id, {})
        grade = str(found.get("suggested_grade") or str(entry.get("Evidence in dogs", "D"))[:1])
        call = str(found.get("suggested_call") or entry.get("My call") or "")
        category = str(entry.get("Category") or "")
        mechanism_text = " ".join(
            str(part).lower()
            for part in [
                (found.get("mechanism") or {}).get("text"),
                entry.get("Mechanism"),
                found.get("summary"),
            ]
            if part
        )
        annotation = curated.get(agent_id)
        notes: list[str] = []
        if annotation is not None:
            targets = tuple(
                TargetLink(link["node"], int(link["sign"]), float(link["confidence"]), True)
                for link in annotation["targets"]
            )
            pk_class, pk = _resolve_pk(annotation["pk"], pk_classes)
            doses = float(annotation["doses_per_day"])
            components = tuple(annotation.get("components") or ())
            microbial = annotation.get("microbial")
            annotated = True
        else:
            seen: dict[str, TargetLink] = {}
            for rule in lexicon:
                if rule["keyword"] in mechanism_text:
                    node = str(rule["node"])
                    candidate = TargetLink(
                        node, int(rule["sign"]), float(rule["confidence"]), False
                    )
                    if node not in seen or candidate.confidence > seen[node].confidence:
                        seen[node] = candidate
            targets = tuple(seen.values())
            pk_class, pk = _resolve_pk("small_polar", pk_classes)
            doses = 1.0
            components = ()
            microbial = None
            annotated = False
            notes.append("targets inferred from mechanism text by keyword, not curated")

        excluded: str | None = None
        if category in EXCLUDED_CATEGORIES:
            excluded = "listed as toxic to dogs"
        elif call in EXCLUDED_CALLS:
            excluded = "catalog call is avoid"
        elif grade == "N":
            excluded = "graded N: failed when tested in dogs or toxic"

        records[agent_id] = AgentRecord(
            agent_id=agent_id,
            name=str(entry.get("Name") or found.get("name") or agent_id),
            category=category,
            grade=grade,
            call=call,
            targets=targets,
            doses_per_day=doses,
            half_life_h=float(pk["half_life_h"]),
            half_life_gsd=float(pk.get("gsd", 2.0)),
            absorption_half_life_h=float(pk["absorption_half_life_h"]),
            bioavailability=float(pk["bioavailability"]),
            pk_class=pk_class,
            components=components,
            microbial=microbial,
            excluded_reason=excluded,
            annotated=annotated,
            notes=tuple(notes),
        )
    return records
