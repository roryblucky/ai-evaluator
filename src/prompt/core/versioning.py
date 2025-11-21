from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from prompt.utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class PromptSpec:
    """A structured representation of a prompt program and metadata."""

    instruction: str
    examples: List[Dict[str, Any]]
    input_key: str
    output_key: str
    metadata: Dict[str, Any]

    def to_text(self) -> str:
        """Render a simple textual prompt for inspection or export."""
        lines = [self.instruction.strip(), "", "Examples:"]
        for ex in self.examples:
            inp = ex.get(self.input_key, "")
            out = ex.get(self.output_key, "")
            lines.append(f"- {self.input_key}: {inp}")
            lines.append(f"  {self.output_key}: {out}")
        return "\n".join(lines)


class VersionManager:
    """Manage prompt versions as JSON snapshots on disk."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _version_path(self, version_id: str) -> Path:
        return self.base_dir / f"{version_id}.json"

    def save_version(
        self,
        spec: PromptSpec,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> str:
        version_id = time.strftime("%Y%m%d-%H%M%S")
        payload = {
            "spec": asdict(spec),
            "metrics": metrics or {},
            "created_at": time.time(),
        }
        path = self._version_path(version_id)
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info("Saved prompt version %s to %s", version_id, path)
        return version_id

    def list_versions(self) -> List[str]:
        return sorted([p.stem for p in self.base_dir.glob("*.json")])

    def load_version(self, version_id: str) -> Dict[str, Any]:
        path = self._version_path(version_id)
        if not path.exists():
            raise FileNotFoundError(f"Version not found: {version_id}")
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)