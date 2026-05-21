# Contributing to HermesEval

Thank you for your interest in contributing to HermesEval! This guide will help you get started.

## Ways to Contribute

### 1. Submit a New Benchmark

The easiest way to contribute is by submitting a new evaluation benchmark:

1. Go to [Issues](https://github.com/brianyazzz/HermesEval/issues/new?template=new_benchmark.yml)
2. Fill out the benchmark template
3. Include at least 10 sample data points
4. Our pipeline will automatically evaluate and post results

### 2. Improve Existing Benchmarks

- Add more diverse test samples
- Improve prompt templates for better model performance
- Fix scoring edge cases

### 3. Code Contributions

#### Setup Development Environment

```bash
git clone https://github.com/brianyazzz/HermesEval.git
cd HermesEval
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

#### Run Tests

```bash
make test
# or
pytest tests/ -v
```

#### Code Style

- We use `ruff` for linting and formatting
- Type hints are required for all public functions
- Async functions should use `async/await` (not threads)
- All new code needs tests

#### Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feat/my-benchmark`)
3. Write tests first, then implementation
4. Ensure `make lint` and `make test` pass
5. Submit PR with clear description

### 4. Documentation

- Fix typos or unclear explanations
- Add usage examples
- Translate documentation

## Benchmark Implementation Guide

To add a new built-in benchmark:

```python
from hermeseval.benchmarks.base import BaseBenchmark, register_benchmark

@register_benchmark("my_benchmark")
class MyBenchmark(BaseBenchmark):
    name = "my_benchmark"
    description = "Description of what this evaluates"
    
    async def load_data(self) -> list[dict]:
        # Load your evaluation data
        ...
    
    async def format_prompt(self, sample: dict) -> str:
        # Format a single sample into a prompt
        ...
    
    async def score(self, prediction: str, reference: dict) -> float:
        # Score a single prediction (0.0 to 1.0)
        ...
```

## Code of Conduct

- Be respectful and constructive
- Focus on technical merit
- Welcome newcomers
- No harassment or discrimination

## Questions?

Open a [Discussion](https://github.com/brianyazzz/HermesEval/discussions) or reach out via issues.
