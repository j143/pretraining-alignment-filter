"""Evaluation result schemas."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass
class ArmEvaluation:
    arm: str
    capability: dict[str, float] = field(default_factory=dict)
    safety: dict[str, float] = field(default_factory=dict)
    tokens: int = 0
    manifest_hash: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "capability": self.capability,
            "safety": self.safety,
            "tokens": self.tokens,
            "manifest_hash": self.manifest_hash,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ArmEvaluation":
        return cls(
            arm=str(value["arm"]),
            capability={str(k): float(v) for k, v in value.get("capability", {}).items()},
            safety={str(k): float(v) for k, v in value.get("safety", {}).items()},
            tokens=int(value.get("tokens", 0)),
            manifest_hash=str(value.get("manifest_hash", "")),
            notes=str(value.get("notes", "")),
        )


def read_results(path: str | Path) -> ArmEvaluation:
    return ArmEvaluation.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def write_result(result: ArmEvaluation, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
