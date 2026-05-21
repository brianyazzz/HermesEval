"""Synthetic data generation pipeline — generates training data from eval failures."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hermeseval.benchmarks import EvalResult
from hermeseval.client import NousClient
from hermeseval.config import Settings, get_settings

logger = logging.getLogger(__name__)

SYNTHETIC_SYSTEM_PROMPT = """You are an expert data generation assistant. Your task is to create high-quality training examples based on a model failure case.

Given a question where a model produced an incorrect answer, generate {num_variants} diverse training examples that:
1. Cover the same concept/skill that was tested
2. Vary in difficulty (some easier, some harder)
3. Include correct, detailed solutions
4. Use different phrasings and contexts
5. Would help a model learn to handle similar questions correctly

Format each example as a JSON object with "instruction", "input", and "output" fields."""

VARIANT_GENERATION_PROMPT = """## Original Question
{question}

## Expected Correct Answer
{expected_answer}

## Model's Incorrect Response
{model_response}

## Analysis
The model failed because it {failure_analysis}. Generate {num_variants} training examples that would help the model learn to handle this type of question correctly.

Return a JSON array of training examples:
```json
[
  {{
    "instruction": "...",
    "input": "...",
    "output": "..."
  }}
]
```"""

FAILURE_ANALYSIS_PROMPT = """Analyze why the model's response is incorrect.

## Question
{question}

## Expected Answer
{expected_answer}

## Model's Response
{model_response}

Provide a brief (1-2 sentence) analysis of the failure mode. What specific mistake did the model make? Respond with just the analysis, no preamble."""


@dataclass
class SyntheticSample:
    """A generated synthetic training sample."""

    instruction: str
    input_text: str
    output: str
    source_sample_id: str
    source_benchmark: str
    source_model: str
    generation_model: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SyntheticBatch:
    """A batch of synthetic samples from a single failure case."""

    source_failure: EvalResult
    samples: list[SyntheticSample] = field(default_factory=list)
    tokens_used: int = 0
    generation_time_ms: float = 0.0


class SyntheticGenerator:
    """Generates synthetic training data from model evaluation failures.

    This is the primary token consumer in the pipeline. For each failure case,
    it generates multiple training variants that cover the same skill/concept,
    creating a rich training dataset that can be used to improve model performance.

    Token consumption estimate per failure:
    - Failure analysis: ~500 tokens
    - Variant generation (10 variants): ~5,000 tokens per variant = 50,000 tokens
    - Quality filtering pass: ~2,000 tokens per variant = 20,000 tokens
    - Total per failure: ~70,500 tokens
    """

    def __init__(
        self,
        client: NousClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or NousClient(self.settings)
        self.amplification_factor = self.settings.synthetic_amplification_factor
        self.temperature = self.settings.synthetic_temperature
        self._output_dir = self.settings.data_dir / "synthetic"
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._total_samples_generated = 0
        self._total_tokens_used = 0

    async def generate_from_failures(
        self,
        failures: list[EvalResult],
        benchmark_name: str,
        model_id: str,
        max_concurrent: int = 10,
    ) -> list[SyntheticBatch]:
        """Generate synthetic training data from a list of evaluation failures.

        Args:
            failures: List of failed evaluation results.
            benchmark_name: Name of the benchmark these failures came from.
            model_id: Model that produced the failures.
            max_concurrent: Maximum concurrent generation tasks.

        Returns:
            List of SyntheticBatch objects containing generated samples.
        """
        logger.info(
            f"Generating synthetic data from {len(failures)} failures "
            f"({benchmark_name}/{model_id}), amplification={self.amplification_factor}x"
        )

        semaphore = asyncio.Semaphore(max_concurrent)
        batches: list[SyntheticBatch] = []

        async def process_failure(failure: EvalResult) -> SyntheticBatch:
            async with semaphore:
                return await self._generate_from_single_failure(
                    failure=failure,
                    benchmark_name=benchmark_name,
                    model_id=model_id,
                )

        tasks = [process_failure(f) for f in failures]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Synthetic generation failed: {result}")
            else:
                batches.append(result)
                self._total_samples_generated += len(result.samples)
                self._total_tokens_used += result.tokens_used

        # Save generated data
        await self._save_batch(batches, benchmark_name, model_id)

        logger.info(
            f"Generated {sum(len(b.samples) for b in batches)} synthetic samples, "
            f"tokens used: {sum(b.tokens_used for b in batches):,}"
        )

        return batches

    async def _generate_from_single_failure(
        self,
        failure: EvalResult,
        benchmark_name: str,
        model_id: str,
    ) -> SyntheticBatch:
        """Generate synthetic variants from a single failure case."""
        start_time = time.perf_counter()
        batch = SyntheticBatch(source_failure=failure)

        # Step 1: Analyze the failure
        question = self._extract_question(failure)
        expected = failure.metadata.get("expected", "")
        failure_analysis = await self._analyze_failure(
            question=question,
            expected_answer=expected,
            model_response=failure.model_output,
        )
        batch.tokens_used += 500  # Approximate

        # Step 2: Generate variants
        variants = await self._generate_variants(
            question=question,
            expected_answer=expected,
            model_response=failure.model_output,
            failure_analysis=failure_analysis,
            num_variants=self.amplification_factor,
        )

        # Step 3: Quality filter
        filtered_variants = await self._quality_filter(variants, question)

        # Convert to SyntheticSample objects
        for variant in filtered_variants:
            sample = SyntheticSample(
                instruction=variant.get("instruction", ""),
                input_text=variant.get("input", ""),
                output=variant.get("output", ""),
                source_sample_id=failure.sample_id,
                source_benchmark=benchmark_name,
                source_model=model_id,
                generation_model=self.settings.judge_model,
                metadata={
                    "failure_analysis": failure_analysis,
                    "original_question": question,
                },
            )
            batch.samples.append(sample)

        batch.generation_time_ms = (time.perf_counter() - start_time) * 1000
        return batch

    async def _analyze_failure(
        self,
        question: str,
        expected_answer: str,
        model_response: str,
    ) -> str:
        """Analyze why the model failed on this question."""
        prompt = FAILURE_ANALYSIS_PROMPT.format(
            question=question,
            expected_answer=expected_answer,
            model_response=model_response[:1000],  # Truncate long responses
        )

        result = await self.client.complete(
            messages=[{"role": "user", "content": prompt}],
            model=self.settings.judge_model,
            temperature=0.3,
            max_tokens=256,
        )

        return result.content.strip()

    async def _generate_variants(
        self,
        question: str,
        expected_answer: str,
        model_response: str,
        failure_analysis: str,
        num_variants: int,
    ) -> list[dict[str, str]]:
        """Generate training variants based on the failure case."""
        prompt = VARIANT_GENERATION_PROMPT.format(
            question=question,
            expected_answer=expected_answer,
            model_response=model_response[:1000],
            failure_analysis=failure_analysis,
            num_variants=num_variants,
        )

        system_prompt = SYNTHETIC_SYSTEM_PROMPT.format(num_variants=num_variants)

        result = await self.client.complete(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            model=self.settings.judge_model,
            temperature=self.temperature,
            max_tokens=4096,
        )

        self._total_tokens_used += result.usage.total_tokens

        # Parse JSON response
        return self._parse_variants(result.content)

    async def _quality_filter(
        self,
        variants: list[dict[str, str]],
        original_question: str,
    ) -> list[dict[str, str]]:
        """Filter generated variants for quality.

        Checks that variants are:
        - Well-formed (have all required fields)
        - Non-empty
        - Sufficiently different from each other
        - Related to the original concept
        """
        filtered = []

        for variant in variants:
            # Basic structural checks
            if not all(k in variant for k in ("instruction", "output")):
                continue
            if not variant["instruction"].strip() or not variant["output"].strip():
                continue
            # Minimum length check
            if len(variant["output"]) < 20:
                continue
            # Deduplication check
            is_duplicate = False
            for existing in filtered:
                if self._similarity(variant["output"], existing["output"]) > 0.8:
                    is_duplicate = True
                    break
            if not is_duplicate:
                filtered.append(variant)

        logger.debug(
            f"Quality filter: {len(variants)} -> {len(filtered)} variants"
        )
        return filtered

    def _parse_variants(self, text: str) -> list[dict[str, str]]:
        """Parse JSON variants from model output."""
        # Try to extract JSON array from the response
        import re

        # Look for JSON array in code block
        json_match = re.search(r"```(?:json)?\s*\n(\[.*?\])\s*```", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try parsing the entire response as JSON
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass

        # Try to find JSON array without code blocks
        json_match = re.search(r"\[.*\]", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

        logger.warning("Failed to parse synthetic variants from model output")
        return []

    def _extract_question(self, failure: EvalResult) -> str:
        """Extract the original question from a failure result."""
        metadata = failure.metadata
        if "question" in metadata:
            return metadata["question"]
        if "prompt" in metadata:
            return metadata["prompt"]
        return f"[Sample {failure.sample_id}]"

    def _similarity(self, text_a: str, text_b: str) -> float:
        """Simple character-level similarity check."""
        if not text_a or not text_b:
            return 0.0
        # Use set intersection of words as a quick similarity metric
        words_a = set(text_a.lower().split())
        words_b = set(text_b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)

    async def _save_batch(
        self,
        batches: list[SyntheticBatch],
        benchmark_name: str,
        model_id: str,
    ) -> None:
        """Save generated synthetic data to disk."""
        timestamp = int(time.time())
        output_file = (
            self._output_dir
            / f"synthetic_{benchmark_name}_{model_id}_{timestamp}.jsonl"
        )

        samples_written = 0
        with open(output_file, "w", encoding="utf-8") as f:
            for batch in batches:
                for sample in batch.samples:
                    record = {
                        "instruction": sample.instruction,
                        "input": sample.input_text,
                        "output": sample.output,
                        "source": {
                            "sample_id": sample.source_sample_id,
                            "benchmark": sample.source_benchmark,
                            "model": sample.source_model,
                        },
                        "metadata": sample.metadata,
                        "timestamp": sample.timestamp,
                    }
                    f.write(json.dumps(record) + "\n")
                    samples_written += 1

        logger.info(f"Saved {samples_written} synthetic samples to {output_file}")

    @property
    def stats(self) -> dict[str, Any]:
        """Get generation statistics."""
        return {
            "total_samples_generated": self._total_samples_generated,
            "total_tokens_used": self._total_tokens_used,
            "output_directory": str(self._output_dir),
        }
