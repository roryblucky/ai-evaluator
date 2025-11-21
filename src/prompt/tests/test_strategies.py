from __future__ import annotations

import unittest

from prompt.core.versioning import PromptSpec
from prompt.core.strategies import FewShotSelectionStrategy, InstructionOptimizationStrategy


class TestStrategies(unittest.TestCase):
    def test_few_shot_selection(self) -> None:
        ds = [
            {"input": "aaaa", "output": "1"},
            {"input": "aa", "output": "2"},
            {"input": "a", "output": "3"},
            {"input": "aaa", "output": "4"},
        ]
        spec = PromptSpec(
            instruction="I",
            examples=ds,
            input_key="input",
            output_key="output",
            metadata={},
        )
        strat = FewShotSelectionStrategy(k=2)
        out = strat.apply(spec, ds)
        self.assertEqual(len(out.examples), 2)
        self.assertEqual(out.examples[0]["input"], "a")
        self.assertEqual(out.examples[1]["input"], "aa")

    def test_instruction_opt_fallback(self) -> None:
        spec = PromptSpec(
            instruction="Do X",
            examples=[{"input": "a", "output": "b"}],
            input_key="input",
            output_key="output",
            metadata={},
        )
        # Use an env var unlikely to exist to trigger fallback.
        strat = InstructionOptimizationStrategy(model="openai/gpt-4o-mini", api_key_env="__NO_KEY__")
        out = strat.apply(spec, spec.examples)
        self.assertIn("instruction_opt", out.metadata)
        self.assertTrue(out.instruction.startswith("Do X"))


if __name__ == "__main__":
    unittest.main()