"""Benchmark registry for HermesEval.

Provides a decorator-based registration system for benchmark implementations.
"""

from typing import Dict, Type

from hermeseval.benchmarks.base import BaseBenchmark

# Global registry mapping benchmark names to their classes
_BENCHMARK_REGISTRY: Dict[str, Type[BaseBenchmark]] = {}


def register_benchmark(name: str):
    """Decorator to register a benchmark class in the global registry.

    Args:
        name: Unique identifier for the benchmark (e.g., "mmlu", "humaneval").

    Returns:
        Decorator that registers the class and returns it unchanged.

    Raises:
        ValueError: If a benchmark with the same name is already registered.

    Example:
        @register_benchmark("my_bench")
        class MyBenchmark(BaseBenchmark):
            ...
    """

    def decorator(cls: Type[BaseBenchmark]) -> Type[BaseBenchmark]:
        if name in _BENCHMARK_REGISTRY:
            raise ValueError(
                f"Benchmark '{name}' is already registered by {_BENCHMARK_REGISTRY[name].__name__}"
            )
        if not issubclass(cls, BaseBenchmark):
            raise TypeError(
                f"Registered benchmark must subclass BaseBenchmark, got {cls.__name__}"
            )
        _BENCHMARK_REGISTRY[name] = cls
        cls.registry_name = name
        return cls

    return decorator


def get_benchmark(name: str) -> Type[BaseBenchmark]:
    """Retrieve a registered benchmark class by name.

    Args:
        name: The registered name of the benchmark.

    Returns:
        The benchmark class.

    Raises:
        KeyError: If no benchmark is registered with that name.
    """
    if name not in _BENCHMARK_REGISTRY:
        available = ", ".join(sorted(_BENCHMARK_REGISTRY.keys()))
        raise KeyError(
            f"Benchmark '{name}' not found. Available: {available or '(none)'}"
        )
    return _BENCHMARK_REGISTRY[name]


def list_benchmarks() -> Dict[str, Type[BaseBenchmark]]:
    """Return a copy of the benchmark registry."""
    return dict(_BENCHMARK_REGISTRY)


def clear_registry():
    """Clear all registered benchmarks. Primarily for testing."""
    _BENCHMARK_REGISTRY.clear()


# Import benchmark modules to trigger registration
from hermeseval.benchmarks import mmlu  # noqa: E402, F401
from hermeseval.benchmarks import humaneval  # noqa: E402, F401
from hermeseval.benchmarks import gsm8k  # noqa: E402, F401
from hermeseval.benchmarks import mt_bench  # noqa: E402, F401
from hermeseval.benchmarks import custom  # noqa: E402, F401
