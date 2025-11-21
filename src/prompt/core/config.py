from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from prompt.utils.logger import get_logger


logger = get_logger(__name__)


DEFAULT_CONFIG_FILENAME = "prompt_config.json"


@dataclass
class PromptConfig:
    """Configuration for prompt optimization and evaluation.

    This configuration file is created by the CLI `init` command and consumed
    by `optimize` and `evaluate` commands.
    """

    model: str = "openai/gpt-4o-mini"
    api_key_env: str = "OPENAI_API_KEY"
    dataset_path: Optional[str] = None
    input_key: str = "input"
    output_key: str = "output"
    strategies: List[str] = None  # e.g., ["few_shot", "instruction_opt"]
    output_dir: str = "prompt_versions"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["strategies"] = self.strategies or []
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PromptConfig":
        return cls(
            model=data.get("model", "openai/gpt-4o-mini"),
            api_key_env=data.get("api_key_env", "OPENAI_API_KEY"),
            dataset_path=data.get("dataset_path"),
            input_key=data.get("input_key", "input"),
            output_key=data.get("output_key", "output"),
            strategies=data.get("strategies") or [],
            output_dir=data.get("output_dir", "prompt_versions"),
        )

    @classmethod
    def load(cls, path: Path) -> "PromptConfig":
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info("Loaded configuration from %s", path)
        return cls.from_dict(data)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info("Saved configuration to %s", path)


def default_config() -> PromptConfig:
    """Create a default configuration."""
    return PromptConfig(
        strategies=["few_shot", "instruction_opt"],
    )