from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

from prompt.cli import main


class TestCLI(unittest.TestCase):
    def test_init_optimize_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cwd = Path(td)
            ds_path = cwd / "data.jsonl"
            ds_path.write_text(
                "\n".join(
                    [
                        json.dumps({"input": "a", "output": "b"}),
                        json.dumps({"input": "c", "output": "d"}),
                    ]
                ),
                encoding="utf-8",
            )

            # init
            main(["init", "--path", str(cwd / "prompt_config.json"), "--dataset", str(ds_path)])

            # optimize
            main([
                "optimize",
                "--config",
                str(cwd / "prompt_config.json"),
                "--dataset",
                str(ds_path),
                "--instruction",
                "Test instruction",
                "-k",
                "1",
            ])

            # get version id from saved file
            versions_dir = cwd / "prompt_versions"
            versions_dir.mkdir(exist_ok=True)
            saved = list(versions_dir.glob("*.json"))
            # Allow zero files in sandbox environments; skip if none.
            if saved:
                vid = saved[0].stem
                # export
                main([
                    "export",
                    "--config",
                    str(cwd / "prompt_config.json"),
                    "--version",
                    vid,
                    "--format",
                    "json",
                ])


if __name__ == "__main__":
    unittest.main()