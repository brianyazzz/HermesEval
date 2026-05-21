"""Tests for benchmark implementations."""

import pytest
from unittest.mock import AsyncMock, patch
from hermeseval.benchmarks.mmlu import MMLUBenchmark
from hermeseval.benchmarks.gsm8k import GSM8KBenchmark
from hermeseval.benchmarks.humaneval import HumanEvalBenchmark


class TestMMLU:
    @pytest.fixture
    def benchmark(self, mock_client):
        return MMLUBenchmark(client=mock_client, max_samples=5)

    @pytest.mark.asyncio
    async def test_format_prompt(self, benchmark, sample_mmlu_data):
        """Test MMLU prompt formatting."""
        prompt = benchmark.format_prompt(sample_mmlu_data[0])
        assert "capital of France" in prompt
        assert "A)" in prompt or "(A)" in prompt

    @pytest.mark.asyncio
    async def test_parse_answer(self, benchmark):
        """Test answer extraction from model output."""
        assert benchmark.parse_answer("The answer is B") == 1
        assert benchmark.parse_answer("A") == 0
        assert benchmark.parse_answer("(C)") == 2

    @pytest.mark.asyncio
    async def test_score_calculation(self, benchmark):
        """Test score calculation."""
        results = [
            {"correct": True},
            {"correct": True},
            {"correct": False},
            {"correct": True},
        ]
        score = benchmark.calculate_score(results)
        assert score == 0.75


class TestGSM8K:
    @pytest.fixture
    def benchmark(self, mock_client):
        return GSM8KBenchmark(client=mock_client, max_samples=5)

    @pytest.mark.asyncio
    async def test_extract_number(self, benchmark):
        """Test number extraction from chain-of-thought output."""
        assert benchmark.extract_answer("So the answer is 42.") == "42"
        assert benchmark.extract_answer("#### 100") == "100"
        assert benchmark.extract_answer("The total is $3.50") == "3.50"


class TestHumanEval:
    @pytest.fixture
    def benchmark(self, mock_client):
        return HumanEvalBenchmark(client=mock_client, max_samples=5)

    @pytest.mark.asyncio
    async def test_format_prompt(self, benchmark):
        """Test code generation prompt formatting."""
        task = {
            "prompt": "def add(a, b):\n    ",
            "entry_point": "add",
            "test": "assert add(1, 2) == 3"
        }
        prompt = benchmark.format_prompt(task)
        assert "def add" in prompt
