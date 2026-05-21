"""Pytest fixtures for HermesEval tests."""

import pytest
from unittest.mock import AsyncMock, MagicMock


@pytest.fixture
def mock_api_response():
    """Mock OpenAI-compatible API response."""
    return {
        "id": "chatcmpl-test123",
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Test response"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 50, "completion_tokens": 100, "total_tokens": 150}
    }


@pytest.fixture
def mock_client():
    """Mock NousClient for testing."""
    client = AsyncMock()
    client.generate.return_value = {
        "content": "The answer is 42.",
        "tokens_used": 150,
        "model": "Hermes-3-Llama-3.1-8B"
    }
    client.token_count = 0
    return client


@pytest.fixture
def sample_mmlu_data():
    """Sample MMLU benchmark data."""
    return [
        {
            "question": "What is the capital of France?",
            "choices": ["London", "Paris", "Berlin", "Madrid"],
            "answer": 1
        },
        {
            "question": "Which planet is closest to the Sun?",
            "choices": ["Venus", "Mercury", "Mars", "Earth"],
            "answer": 1
        }
    ]


@pytest.fixture
def sample_gsm8k_data():
    """Sample GSM8K benchmark data."""
    return [
        {
            "question": "If John has 5 apples and buys 3 more, how many does he have?",
            "answer": "8"
        },
        {
            "question": "A store sells 12 items per hour. How many in 5 hours?",
            "answer": "60"
        }
    ]
