"""Tests for the evaluation orchestrator."""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from hermeseval.evaluator import Evaluator
from hermeseval.config import EvalConfig


@pytest.fixture
def eval_config():
    return EvalConfig(
        models=["Hermes-3-Llama-3.1-8B"],
        benchmarks=["mmlu", "gsm8k"],
        max_samples=10,
        parallel_workers=2,
    )


@pytest.fixture
def evaluator(eval_config, mock_client):
    return Evaluator(config=eval_config, client=mock_client)


class TestEvaluator:
    @pytest.mark.asyncio
    async def test_run_single_benchmark(self, evaluator, mock_client):
        """Test running a single benchmark evaluation."""
        with patch("hermeseval.evaluator.BenchmarkRegistry.get") as mock_get:
            mock_bench = AsyncMock()
            mock_bench.name = "mmlu"
            mock_bench.run.return_value = {
                "score": 0.85,
                "total_samples": 10,
                "correct": 8,
                "tokens_used": 5000
            }
            mock_get.return_value = mock_bench

            results = await evaluator.run_benchmark("mmlu", "Hermes-3-Llama-3.1-8B")
            assert results["score"] == 0.85
            assert results["tokens_used"] == 5000

    @pytest.mark.asyncio
    async def test_run_all_benchmarks(self, evaluator):
        """Test running all configured benchmarks."""
        with patch.object(evaluator, "run_benchmark") as mock_run:
            mock_run.return_value = {"score": 0.9, "tokens_used": 1000}
            results = await evaluator.run_all()
            assert len(results) == 2  # mmlu + gsm8k

    @pytest.mark.asyncio
    async def test_token_tracking(self, evaluator, mock_client):
        """Test that token usage is tracked across evaluations."""
        mock_client.token_count = 5000
        usage = evaluator.get_token_usage()
        assert isinstance(usage, dict)

    def test_config_validation(self, eval_config):
        """Test evaluation config validation."""
        assert len(eval_config.models) > 0
        assert len(eval_config.benchmarks) > 0
        assert eval_config.max_samples > 0
