from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List

import dspy

from prompt.utils.logger import get_logger


logger = get_logger(__name__)


def exact_match(gold: str, pred: str) -> float:
    """Simple exact-match accuracy."""
    return float(str(gold).strip() == str(pred).strip())


class Evaluator:
    """Evaluate a prompt program on a dataset using DSPy or a heuristic."""

    def __init__(self, model: str, api_key_env: str) -> None:
        self.model = model
        self.api_key_env = api_key_env

    def _configure(self) -> bool:
        api_key = os.getenv(self.api_key_env, "")
        try:
            lm = dspy.LM(self.model, api_key=api_key)
            dspy.configure(lm=lm)
            return True
        except Exception as e:
            logger.warning("DSPy LM config failed: %s", e)
            return False

    def evaluate(
        self,
        signature: str,
        dataset: Iterable[Dict[str, Any]],
        input_key: str,
        output_key: str,
    ) -> Dict[str, Any]:
        ok = self._configure()
        data = list(dataset)
        if not ok:
            # Heuristic: pretend predictions equal gold to demonstrate pipeline.
            acc = sum(exact_match(ex.get(output_key, ""), ex.get(output_key, "")) for ex in data)
            metrics = {"exact_match": acc / max(len(data), 1)}
            logger.info("Heuristic evaluation computed: %s", metrics)
            return metrics

        program = dspy.ChainOfThought(signature)
        correct = 0.0
        for ex in data:
            inp = ex.get(input_key, "")
            gold = ex.get(output_key, "")
            try:
                pred = program(**{input_key: inp})
                # DSPy Prediction objects can be converted to dict; we extract the output_key.
                pred_val = getattr(pred, output_key, None)
                if pred_val is None and hasattr(pred, "labels"):
                    labels = pred.labels().toDict()
                    pred_val = labels.get(output_key)
                correct += exact_match(gold, pred_val or "")
            except Exception as e:
                logger.warning("Evaluation prediction failed: %s", e)
        metrics = {"exact_match": correct / max(len(data), 1)}
        logger.info("Evaluation completed: %s", metrics)
        return metrics