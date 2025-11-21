from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from prompt.utils.logger import get_logger
from prompt.core.versioning import PromptSpec, VersionManager
from prompt.core.strategies import (
    OptimizationStrategy,
    FewShotSelectionStrategy,
    InstructionOptimizationStrategy,
)


logger = get_logger(__name__)


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    """Load a JSONL dataset where each line is a JSON object."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    logger.info("Loaded %d rows from dataset %s", len(rows), path)
    return rows


class PromptOptimizer:
    """Compose optimization strategies to evolve a prompt spec."""

    def __init__(
        self,
        strategies: Sequence[OptimizationStrategy],
        version_dir: Path,
    ) -> None:
        self.strategies = list(strategies)
        self.versioning = VersionManager(version_dir)

    def optimize(
        self,
        instruction: str,
        dataset: List[Dict[str, Any]],
        input_key: str,
        output_key: str,
        metadata: Dict[str, Any],
    ) -> str:
        spec = PromptSpec(
            instruction=instruction,
            examples=dataset,
            input_key=input_key,
            output_key=output_key,
            metadata=metadata,
        )
        for strat in self.strategies:
            spec = strat.apply(spec, dataset)
        version_id = self.versioning.save_version(spec, metrics={})
        return version_id

    def export(self, version_id: str, fmt: str = "json") -> str:
        payload = self.versioning.load_version(version_id)
        spec = payload.get("spec", {})
        if fmt == "json":
            return json.dumps(spec, ensure_ascii=False, indent=2)
        if fmt == "txt":
            ps = PromptSpec(
                instruction=spec.get("instruction", ""),
                examples=spec.get("examples", []),
                input_key=spec.get("input_key", "input"),
                output_key=spec.get("output_key", "output"),
                metadata=spec.get("metadata", {}),
            )
            return ps.to_text()
        raise ValueError(f"Unsupported export format: {fmt}")