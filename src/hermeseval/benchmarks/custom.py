"""Custom community-submitted benchmark loader."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

from hermeseval.benchmarks import BaseBenchmark, EvalSample, register_benchmark

logger = logging.getLogger(__name__)


@register_benchmark("custom")
class CustomBenchmark(BaseBenchmark):
    """Loader for community-submitted custom benchmarks.

    Custom benchmarks are defined as YAML or JSON files with the following schema:

    ```yaml
    name: my_benchmark
    description: "Tests model ability to..."
    version: "1.0.0"
    category: reasoning  # or coding, math, writing, etc.
    scoring: exact_match  # or contains, regex, judge
    generation_params:
      temperature: 0.0
      max_tokens: 512
    samples:
      - id: sample_1
        messages:
          - role: system
            content: "You are..."
          - role: user
            content: "Question..."
        expected: "Expected answer"
        metadata:
          difficulty: hard
    ```
    """

    name = "custom"
    description = "Community-submitted custom benchmark"
    version = "1.0.0"

    def __init__(
        self,
        benchmark_path: str | Path | None = None,
        benchmark_data: dict[str, Any] | None = None,
        max_samples: int = 10000,
        **kwargs: Any,
    ) -> None:
        super().__init__(max_samples=max_samples, **kwargs)
        self.benchmark_path = Path(benchmark_path) if benchmark_path else None
        self.benchmark_data = benchmark_data
        self._config: dict[str, Any] = {}
        self._scoring_method: str = "exact_match"

    async def load_samples(self) -> list[EvalSample]:
        """Load samples from a custom benchmark definition file."""
        config = self._load_config()
        self._config = config
        self._scoring_method = config.get("scoring", "exact_match")

        # Override benchmark metadata
        self.name = config.get("name", "custom")
        self.description = config.get("description", "Custom benchmark")
        self.version = config.get("version", "1.0.0")

        samples: list[EvalSample] = []
        raw_samples = config.get("samples", [])

        for item in raw_samples:
            if len(samples) >= self.max_samples:
                break

            messages = item.get("messages", [])
            if not messages:
                # Simple format: just question and answer
                messages = [
                    {"role": "user", "content": item.get("question", item.get("input", ""))},
                ]
                if "system" in item:
                    messages.insert(0, {"role": "system", "content": item["system"]})

            samples.append(
                EvalSample(
                    id=item.get("id", f"custom_{len(samples)}"),
                    input_messages=messages,
                    expected_output=item.get("expected", item.get("answer", None)),
                    metadata=item.get("metadata", {}),
                )
            )

        logger.info(
            f"Loaded {len(samples)} samples from custom benchmark '{self.name}'"
        )
        return samples

    def _load_config(self) -> dict[str, Any]:
        """Load benchmark configuration from file or data."""
        if self.benchmark_data:
            return self.benchmark_data

        if self.benchmark_path is None:
            raise ValueError("Either benchmark_path or benchmark_data must be provided")

        path = self.benchmark_path
        if not path.exists():
            raise FileNotFoundError(f"Benchmark file not found: {path}")

        content = path.read_text(encoding="utf-8")

        if path.suffix in (".yml", ".yaml"):
            return yaml.safe_load(content)
        elif path.suffix == ".json":
            return json.loads(content)
        else:
            raise ValueError(f"Unsupported benchmark file format: {path.suffix}")

    async def score_response(
        self, sample: EvalSample, model_output: str
    ) -> tuple[float, bool]:
        """Score based on the configured scoring method."""
        expected = sample.expected_output
        if expected is None:
            # No expected output — requires judge scoring
            return 0.5, True

        output = model_output.strip()
        expected = expected.strip()

        if self._scoring_method == "exact_match":
            correct = output == expected
            return (1.0 if correct else 0.0), correct

        elif self._scoring_method == "contains":
            correct = expected.lower() in output.lower()
            return (1.0 if correct else 0.0), correct

        elif self._scoring_method == "regex":
            import re
            match = re.search(expected, output, re.IGNORECASE)
            correct = match is not None
            return (1.0 if correct else 0.0), correct

        elif self._scoring_method == "case_insensitive":
            correct = output.lower() == expected.lower()
            return (1.0 if correct else 0.0), correct

        elif self._scoring_method == "numeric":
            try:
                expected_num = float(expected.replace(",", ""))
                output_num = float(output.replace(",", ""))
                correct = abs(expected_num - output_num) < 1e-6
                return (1.0 if correct else 0.0), correct
            except ValueError:
                return 0.0, False

        elif self._scoring_method == "judge":
            # Placeholder — actual judge scoring happens in judge.py
            return 0.5, True

        else:
            logger.warning(f"Unknown scoring method: {self._scoring_method}")
            correct = output == expected
            return (1.0 if correct else 0.0), correct

    def get_generation_params(self) -> dict[str, Any]:
        """Get generation params from config or use defaults."""
        return self._config.get("generation_params", {
            "temperature": 0.0,
            "max_tokens": 2048,
            "top_p": 1.0,
        })


def load_custom_benchmarks(directory: str | Path) -> list[CustomBenchmark]:
    """Load all custom benchmarks from a directory.

    Args:
        directory: Path to directory containing benchmark YAML/JSON files.

    Returns:
        List of CustomBenchmark instances.
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        logger.warning(f"Custom benchmarks directory not found: {dir_path}")
        return []

    benchmarks: list[CustomBenchmark] = []
    patterns = ["*.yaml", "*.yml", "*.json"]

    for pattern in patterns:
        for filepath in dir_path.glob(pattern):
            try:
                benchmark = CustomBenchmark(benchmark_path=filepath)
                benchmarks.append(benchmark)
                logger.info(f"Loaded custom benchmark from {filepath}")
            except Exception as e:
                logger.error(f"Failed to load custom benchmark {filepath}: {e}")

    return benchmarks
