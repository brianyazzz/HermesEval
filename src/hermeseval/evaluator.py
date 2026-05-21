"""Main evaluation orchestrator with parallel execution and token tracking."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from hermeseval.benchmarks import (
    BaseBenchmark,
    BenchmarkResult,
    EvalResult,
    EvalSample,
    get_benchmark,
    list_benchmarks,
)
from hermeseval.client import NousClient
from hermeseval.config import Settings, get_settings
from hermeseval.metrics import MetricsCollector

logger = logging.getLogger(__name__)


@dataclass
class EvalRun:
    """Represents a complete evaluation run."""

    run_id: str
    models: list[str]
    benchmarks: list[str]
    started_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    results: dict[str, dict[str, BenchmarkResult]] = field(default_factory=dict)
    total_tokens: int = 0
    status: str = "pending"
    errors: list[str] = field(default_factory=list)


class Evaluator:
    """Main evaluation orchestrator.

    Coordinates parallel evaluation of multiple models across multiple benchmarks,
    handles retry logic, tracks token usage, and aggregates results.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        client: NousClient | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or NousClient(self.settings)
        self.metrics = metrics or MetricsCollector(self.settings)
        self._active_runs: dict[str, EvalRun] = {}

    async def run_evaluation(
        self,
        models: list[str] | None = None,
        benchmarks: list[str] | None = None,
        max_samples: int | None = None,
        generate_synthetic: bool = False,
    ) -> EvalRun:
        """Run a complete evaluation across models and benchmarks.

        Args:
            models: List of model IDs to evaluate. Defaults to all configured models.
            benchmarks: List of benchmark names. Defaults to all registered benchmarks.
            max_samples: Override max samples per benchmark.
            generate_synthetic: Whether to generate synthetic data from failures.

        Returns:
            EvalRun with all results.
        """
        models = models or self.settings.model_ids
        benchmarks = benchmarks or list_benchmarks()
        max_samples = max_samples or self.settings.eval_max_samples

        run_id = f"eval_{int(time.time())}_{'-'.join(benchmarks)}"
        run = EvalRun(run_id=run_id, models=models, benchmarks=benchmarks)
        run.status = "running"
        self._active_runs[run_id] = run

        logger.info(
            f"Starting evaluation run {run_id}: "
            f"{len(models)} models × {len(benchmarks)} benchmarks"
        )

        try:
            for model_id in models:
                run.results[model_id] = {}

                for benchmark_name in benchmarks:
                    try:
                        benchmark = get_benchmark(
                            benchmark_name, max_samples=max_samples
                        )
                        result = await self._run_single_benchmark(
                            model_id=model_id,
                            benchmark=benchmark,
                        )
                        run.results[model_id][benchmark_name] = result
                        run.total_tokens += result.total_tokens

                        logger.info(
                            f"[{model_id}] {benchmark_name}: "
                            f"accuracy={result.accuracy:.3f}, "
                            f"tokens={result.total_tokens:,}"
                        )

                        # Track metrics
                        await self.metrics.record_benchmark_result(result)

                    except Exception as e:
                        error_msg = f"Error in {model_id}/{benchmark_name}: {e}"
                        logger.error(error_msg)
                        run.errors.append(error_msg)

            run.status = "completed"
            run.completed_at = time.time()

            # Generate synthetic data from failures if requested
            if generate_synthetic:
                await self._trigger_synthetic_generation(run)

        except Exception as e:
            run.status = "failed"
            run.errors.append(f"Fatal error: {e}")
            logger.exception("Evaluation run failed")

        finally:
            self._active_runs.pop(run_id, None)

        logger.info(
            f"Evaluation run {run_id} {run.status}: "
            f"total_tokens={run.total_tokens:,}"
        )
        return run

    async def _run_single_benchmark(
        self,
        model_id: str,
        benchmark: BaseBenchmark,
    ) -> BenchmarkResult:
        """Run a single benchmark against a single model."""
        samples = await benchmark.get_samples()
        gen_params = benchmark.get_generation_params()

        logger.info(
            f"Running {benchmark.name} on {model_id}: {len(samples)} samples"
        )

        results: list[EvalResult] = []
        failures: list[EvalResult] = []

        # Process in batches for better throughput
        batch_size = self.settings.eval_batch_size
        for batch_start in range(0, len(samples), batch_size):
            batch = samples[batch_start : batch_start + batch_size]
            batch_results = await self._evaluate_batch(
                model_id=model_id,
                benchmark=benchmark,
                samples=batch,
                gen_params=gen_params,
            )

            for result in batch_results:
                results.append(result)
                if not result.correct:
                    failures.append(result)

            # Log progress
            completed = min(batch_start + batch_size, len(samples))
            logger.debug(
                f"Progress: {completed}/{len(samples)} samples "
                f"({len(failures)} failures so far)"
            )

        # Compute aggregated metrics
        total_tokens = sum(r.tokens_used for r in results)
        total_latency = sum(r.latency_ms for r in results)
        scores = [r.score for r in results]
        sorted_scores = sorted(scores)

        accuracy = sum(1 for r in results if r.correct) / len(results) if results else 0.0
        mean_score = sum(scores) / len(scores) if scores else 0.0
        median_score = (
            sorted_scores[len(sorted_scores) // 2] if sorted_scores else 0.0
        )

        return BenchmarkResult(
            benchmark_name=benchmark.name,
            model_id=model_id,
            total_samples=len(samples),
            completed_samples=len(results),
            accuracy=accuracy,
            mean_score=mean_score,
            median_score=median_score,
            total_tokens=total_tokens,
            total_latency_ms=total_latency,
            mean_latency_ms=total_latency / len(results) if results else 0.0,
            results=results,
            failures=failures,
            metadata={
                "benchmark_version": benchmark.version,
                "generation_params": gen_params,
            },
        )

    async def _evaluate_batch(
        self,
        model_id: str,
        benchmark: BaseBenchmark,
        samples: list[EvalSample],
        gen_params: dict[str, Any],
    ) -> list[EvalResult]:
        """Evaluate a batch of samples concurrently."""
        tasks = [
            self._evaluate_single(model_id, benchmark, sample, gen_params)
            for sample in samples
        ]
        return await asyncio.gather(*tasks)

    async def _evaluate_single(
        self,
        model_id: str,
        benchmark: BaseBenchmark,
        sample: EvalSample,
        gen_params: dict[str, Any],
    ) -> EvalResult:
        """Evaluate a single sample."""
        try:
            messages = benchmark.format_prompt(sample)
            result = await self.client.complete(
                messages=messages,
                model=model_id,
                **gen_params,
            )

            score, correct = await benchmark.score_response(
                sample, result.content
            )

            return EvalResult(
                sample_id=sample.id,
                model_id=model_id,
                model_output=result.content,
                score=score,
                correct=correct,
                latency_ms=result.latency_ms,
                tokens_used=result.usage.total_tokens,
                metadata={
                    "finish_reason": result.finish_reason,
                    "expected": sample.expected_output,
                },
            )

        except Exception as e:
            logger.warning(
                f"Failed to evaluate sample {sample.id}: {e}",
                extra={"model": model_id, "benchmark": benchmark.name},
            )
            return EvalResult(
                sample_id=sample.id,
                model_id=model_id,
                model_output="",
                score=0.0,
                correct=False,
                latency_ms=0.0,
                tokens_used=0,
                error=str(e),
            )

    async def _trigger_synthetic_generation(self, run: EvalRun) -> None:
        """Trigger synthetic data generation from evaluation failures."""
        from hermeseval.synthetic import SyntheticGenerator

        generator = SyntheticGenerator(
            client=self.client, settings=self.settings
        )

        for model_id, benchmark_results in run.results.items():
            for benchmark_name, result in benchmark_results.items():
                if result.failures:
                    logger.info(
                        f"Generating synthetic data from {len(result.failures)} "
                        f"failures in {model_id}/{benchmark_name}"
                    )
                    await generator.generate_from_failures(
                        failures=result.failures,
                        benchmark_name=benchmark_name,
                        model_id=model_id,
                    )

    async def close(self) -> None:
        """Clean up resources."""
        await self.client.close()
        await self.metrics.close()

    async def __aenter__(self) -> "Evaluator":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()
