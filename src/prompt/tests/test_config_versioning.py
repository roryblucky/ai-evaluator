from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

from prompt.core.config import PromptConfig, DEFAULT_CONFIG_FILENAME, default_config
from prompt.core.versioning import PromptSpec, VersionManager


class TestConfigAndVersioning(unittest.TestCase):
    def test_config_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / DEFAULT_CONFIG_FILENAME
            cfg = default_config()
            cfg.dataset_path = "dataset.jsonl"
            cfg.save(path)
            loaded = PromptConfig.load(path)
            self.assertEqual(loaded.dataset_path, "dataset.jsonl")

    def test_version_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = VersionManager(Path(td))
            spec = PromptSpec(
                instruction="Test",
                examples=[{"input": "a", "output": "b"}],
                input_key="input",
                output_key="output",
                metadata={"x": 1},
            )
            vid = vm.save_version(spec, metrics={"exact_match": 1.0})
            self.assertTrue(vid)
            payload = vm.load_version(vid)
            self.assertIn("spec", payload)
            self.assertEqual(payload["metrics"]["exact_match"], 1.0)


if __name__ == "__main__":
    unittest.main()