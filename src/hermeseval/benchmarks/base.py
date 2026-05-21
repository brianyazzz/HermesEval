"""Abstract base class for all HermesEval benchmarks."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import time


@dataclass
class EvalSample:
    """A single evaluation sample with input, expected output, and metadata."""

    id: str
    prompt: str
    messages: Optional[List[Dict[str, str]]] = None
    expected: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    """Result of evaluating a single sample."""

    sample_id: str
    model_output: str
    score: float
    correct: bool
    latency_ms: float = 0.0
    tokens_used: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkReport:
    """Aggregated results for a full benchmark run."""

    benchmark_name: str
    model: str
    total_samples: int
    completed_samples: int
    accuracy: float
    mean_score: float
    total_tokens: int
    total_latency_ms: float
    results: List[EvalResult] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseBenchmark(ABC):
    """Abstract base class that all benchmarks must implement.

    Subclasses must implement:
        - load_dataset(): Load and prepare evaluation samples
        - format_prompt(sample): Convert a sample into API-ready format
        - score_response(sample, response): Score a model's response

    Optional overrides:
        - setup(): One-time initialization (download data, etc.)
        - teardown(): Cleanup after evaluation
        - aggregate_results(results): Custom aggregation logic
    """

    registry_name: str = ""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize benchmark with optional configuration.

        Args:
            config: Benchmark-specific configuration dictionary.
        """
        self.config = config or {}
        self.samples: List[EvalSample] = []

    @abstractmethod
    def load_dataset(self, split: str = "test", limit: Optional[int] = None) -> List[EvalSample]:
        """Load evaluation samples from the dataset source.

        Args:
            split: Dataset split to load (e.g., "test", "validation").
            limit: Maximum number of samples to load (None for all).

        Returns:
            List of EvalSample instances ready for evaluation.
        """
        ...

    @abstractmethod
    def format_prompt(self, sample: EvalSample) -> List[Dict[str, str]]:
        """Format a sample into messages for the chat completion API.

        Args:
            sample: The evaluation sample to format.

        Returns:
            List of message dicts with 'role' and 'content' keys.
        """
        ...

    @abstractmethod
    def score_response(self, sample: EvalSample, response: str) -> EvalResult:
        """Score a model's response against the expected answer.

        Args:
            sample: The original evaluation sample.
            response: The model's generated response text.

        Returns:
            EvalResult with score and correctness determination.
        """
        ...

    def setup(self) -> None:
        """Optional one-time setup before evaluation begins."""
        pass

    def teardown(self) -> None:
        """Optional cleanup after evaluation completes."""
        pass

    def aggregate_results(self, results: List[EvalResult]) -> BenchmarkReport:
        """Aggregate individual results into a benchmark report.

        Args:
            results: List of individual evaluation results.

        Returns:
            BenchmarkReport with aggregated metrics.
        """
        if not results:
            return BenchmarkReport(
                benchmark_name=self.registry_name,
                model="unknown",
                total_samples=0,
                completed_samples=0,
                accuracy=0.0,
                mean_score=0.0,
                total_tokens=0,
                total_latency_ms=0.0,
                results=results,
            )

        correct_count = sum(1 for r in results if r.correct)
        total_score = sum(r.score for r in results)
        total_tokens = sum(r.tokens_used for r in results)
        total_latency = sum(r.latency_ms for r in results)

        return BenchmarkReport(
            benchmark_name=self.registry_name,
            model=results[0].metadata.get("model", "unknown"),
            total_samples=len(self.samples),
            completed_samples=len(results),
            accuracy=correct_count / len(results) if results else 0.0,
            mean_score=total_score / len(results) if results else 0.0,
            total_tokens=total_tokens,
            total_latency_ms=total_latency,
            results=results,
        )

    def get_generation_params(self) -> Dict[str, Any]:
        """Return default generation parameters for this benchmark.

        Subclasses can override to set temperature, max_tokens, etc.
        """
        return {
            "temperature": 0.0,
            "max_tokens": 2048,
        }
