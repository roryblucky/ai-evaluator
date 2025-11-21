from __future__ import annotations

import os
from typing import Any, Dict, List, Sequence

import dspy

from prompt.utils.logger import get_logger
from prompt.core.versioning import PromptSpec


logger = get_logger(__name__)


class OptimizationStrategy:
    """Base class for optimization strategies."""

    def apply(self, spec: PromptSpec, dataset: Sequence[Dict[str, Any]]) -> PromptSpec:
        raise NotImplementedError


class FewShotSelectionStrategy(OptimizationStrategy):
    """Select a subset of examples as few-shot demonstrations.

    The default heuristic prefers shorter inputs to keep prompts concise.
    """

    def __init__(self, k: int = 5) -> None:
        self.k = k

    def apply(self, spec: PromptSpec, dataset: Sequence[Dict[str, Any]]) -> PromptSpec:
        input_key = spec.input_key
        sorted_ds = sorted(dataset, key=lambda ex: len(str(ex.get(input_key, ""))))
        selected = list(sorted_ds[: self.k])
        logger.info("Selected %d examples for few-shot prompting", len(selected))
        return PromptSpec(
            instruction=spec.instruction,
            examples=selected,
            input_key=spec.input_key,
            output_key=spec.output_key,
            metadata={**spec.metadata, "few_shot_k": self.k},
        )


class InstructionOptimizationStrategy(OptimizationStrategy):
    """Optimize the instruction string using DSPy optimizers.

    If the LM is not configured (e.g., missing API key), falls back to a
    lightweight heuristic that appends clarity hints.
    """

    def __init__(self, model: str, api_key_env: str) -> None:
        self.model = model
        self.api_key_env = api_key_env

    def _configure_dspy(self) -> bool:
        api_key = os.getenv(self.api_key_env, "")
        provider = (self.model.split("/", 1)[0] or "").lower()
        if provider in {"openai", "anthropic", "azure", "databricks"} and not api_key:
            logger.warning("Missing API key for provider '%s' in %s", provider, self.api_key_env)
            return False
        try:
            lm = dspy.LM(self.model, api_key=api_key)
            dspy.configure(lm=lm)
            return True
        except Exception as e:
            logger.warning("Failed to configure DSPy LM: %s", e)
            return False

    def apply(self, spec: PromptSpec, dataset: Sequence[Dict[str, Any]]) -> PromptSpec:
        ok = self._configure_dspy()
        if not ok:
            improved = (
                spec.instruction.strip()
                + "\n\nFollow the format strictly. Be concise and deterministic."
            )
            logger.info("Applied heuristic instruction optimization")
            return PromptSpec(
                instruction=improved,
                examples=spec.examples,
                input_key=spec.input_key,
                output_key=spec.output_key,
                metadata={**spec.metadata, "instruction_opt": "heuristic"},
            )

        # Build a simple DSPy program with a signature derived from spec.
        signature = f"{spec.input_key} -> {spec.output_key}"
        program = dspy.ChainOfThought(signature)

        # Use a small subset for optimization.
        train = [
            {
                spec.input_key: ex.get(spec.input_key, ""),
                spec.output_key: ex.get(spec.output_key, ""),
            }
            for ex in spec.examples
        ]

        try:
            metric_fn = lambda gold, pred: float(gold == pred)
            optimizer = dspy.MIPROv2(metric=metric_fn)
            optimized_program = optimizer.compile(program, trainset=train)
            # Extract the optimized instruction if available.
            # DSPy programs expose internal prompt via .signature or .instruction.
            improved_instruction = getattr(optimized_program, "instruction", None)
            if not improved_instruction:
                improved_instruction = f"Optimized {signature}: Provide accurate outputs."
            logger.info("Optimized instruction via DSPy")
            return PromptSpec(
                instruction=str(improved_instruction),
                examples=spec.examples,
                input_key=spec.input_key,
                output_key=spec.output_key,
                metadata={**spec.metadata, "instruction_opt": "dspy_mipro"},
            )
        except Exception as e:
            logger.warning("DSPy optimization failed, using heuristic: %s", e)
            improved = (
                spec.instruction.strip()
                + "\n\nRespond deterministically with the expected fields."
            )
            return PromptSpec(
                instruction=improved,
                examples=spec.examples,
                input_key=spec.input_key,
                output_key=spec.output_key,
                metadata={**spec.metadata, "instruction_opt": "fallback"},
            )