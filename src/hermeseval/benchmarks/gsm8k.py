"""GSM8K math reasoning benchmark implementation."""

from __future__ import annotations

import logging
import re
from typing import Any

from datasets import load_dataset

from hermeseval.benchmarks import BaseBenchmark, EvalSample, register_benchmark

logger = logging.getLogger(__name__)


@register_benchmark("gsm8k")
class GSM8KBenchmark(BaseBenchmark):
    """GSM8K benchmark — grade school math reasoning with chain-of-thought."""

    name = "gsm8k"
    description = "Grade School Math 8K — multi-step arithmetic reasoning"
    version = "1.0.0"

    def __init__(
        self,
        max_samples: int = 1319,
        use_cot: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(max_samples=max_samples, **kwargs)
        self.use_cot = use_cot

    async def load_samples(self) -> list[EvalSample]:
        """Load GSM8K samples from HuggingFace."""
        dataset = load_dataset("openai/gsm8k", "main", split="test")
        samples: list[EvalSample] = []

        for i, item in enumerate(dataset):
            if len(samples) >= self.max_samples:
                break

            question = item["question"]
            answer_text = item["answer"]
            # Extract the final numeric answer after ####
            final_answer = self._extract_ground_truth(answer_text)

            system_prompt = (
                "You are a helpful math tutor. Solve the following math problem step by step. "
                "Show your reasoning clearly, then provide your final numeric answer on the last "
                "line in the format: #### <number>"
            )

            if not self.use_cot:
                system_prompt = (
                    "You are a math assistant. Solve the following problem and respond with "
                    "only the final numeric answer in the format: #### <number>"
                )

            samples.append(
                EvalSample(
                    id=f"gsm8k_{i}",
                    input_messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": question},
                    ],
                    expected_output=final_answer,
                    metadata={
                        "question": question,
                        "full_solution": answer_text,
                    },
                )
            )

        logger.info(f"Loaded {len(samples)} GSM8K samples")
        return samples

    def _extract_ground_truth(self, answer_text: str) -> str:
        """Extract the numeric answer after #### from the dataset."""
        match = re.search(r"####\s*(.+)", answer_text)
        if match:
            return match.group(1).strip().replace(",", "")
        # Fallback: try to find the last number
        numbers = re.findall(r"-?\d+(?:\.\d+)?", answer_text)
        return numbers[-1] if numbers else ""

    async def score_response(
        self, sample: EvalSample, model_output: str
    ) -> tuple[float, bool]:
        """Score by comparing the extracted numeric answer."""
        expected = sample.expected_output
        predicted = self._extract_predicted_answer(model_output)

        if predicted is None:
            return 0.0, False

        try:
            expected_num = float(expected.replace(",", ""))
            predicted_num = float(predicted.replace(",", ""))
            correct = abs(expected_num - predicted_num) < 1e-6
            return (1.0 if correct else 0.0), correct
        except (ValueError, TypeError):
            # Fall back to string comparison
            correct = predicted.strip() == expected.strip()
            return (1.0 if correct else 0.0), correct

    def _extract_predicted_answer(self, text: str) -> str | None:
        """Extract the predicted numeric answer from model output."""
        text = text.strip()

        # Look for #### pattern first
        match = re.search(r"####\s*(.+?)(?:\n|$)", text)
        if match:
            answer = match.group(1).strip()
            # Clean up common formatting
            answer = answer.replace("$", "").replace(",", "").strip()
            return answer

        # Look for "the answer is X" pattern
        match = re.search(
            r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*\$?\s*(-?\d[\d,]*\.?\d*)",
            text,
            re.IGNORECASE,
        )
        if match:
            return match.group(1).replace(",", "")

        # Look for boxed answer (LaTeX style)
        match = re.search(r"\\boxed\{([^}]+)\}", text)
        if match:
            return match.group(1).replace(",", "").replace("$", "")

        # Last number in the text
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", text)
        if numbers:
            return numbers[-1].replace(",", "")

        return None

    def get_generation_params(self) -> dict[str, Any]:
        """GSM8K uses low temperature with enough tokens for chain-of-thought."""
        return {
            "temperature": 0.0,
            "max_tokens": 1024,
            "top_p": 1.0,
        }
