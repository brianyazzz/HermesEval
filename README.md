<p align="center">
  <img src="https://img.shields.io/badge/HermesEval-v0.1.0-blue?style=for-the-badge" alt="Version"/>
  <img src="https://img.shields.io/badge/Python-3.10+-green?style=for-the-badge&logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/License-Apache_2.0-orange?style=for-the-badge" alt="License"/>
  <img src="https://img.shields.io/badge/CI-Passing-brightgreen?style=for-the-badge&logo=github-actions" alt="CI"/>
  <img src="https://img.shields.io/badge/Evaluations-Daily-purple?style=for-the-badge" alt="Evals"/>
</p>

<h1 align="center">⚡ HermesEval</h1>

<p align="center">
  <strong>Automated evaluation framework for Nous Research Hermes models</strong><br/>
  Continuous benchmarking · Community-driven · Fully open-source
</p>

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        HermesEval Pipeline                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌───────────┐    ┌──────────────┐    ┌───────────────────────┐    │
│  │  Trigger  │───▶│  Eval Engine │───▶│   Results Aggregator  │    │
│  │  (Cron /  │    │              │    │                       │    │
│  │  Manual)  │    │  ┌────────┐  │    │  ┌─────────────────┐  │    │
│  └───────────┘    │  │Bench 1 │  │    │  │  Leaderboard    │  │    │
│                   │  │Bench 2 │  │    │  │  Generator      │  │    │
│  ┌───────────┐    │  │Bench N │  │    │  └─────────────────┘  │    │
│  │   Nous    │◀──▶│  └────────┘  │    │           │           │    │
│  │   API     │    └──────────────┘    └───────────┼───────────┘    │
│  │  (v1)     │                                    │                │
│  └───────────┘         Models:                    ▼                │
│                   • Hermes-3-Llama-3.1-8B    ┌─────────┐           │
│                   • Hermes-3-Llama-3.1-70B   │ Publish │           │
│                   • DeepHermes-3-Llama-3.1-8B│ (HF/GH) │           │
│                                              └─────────┘           │
└─────────────────────────────────────────────────────────────────────┘
```

## Features

- **🔄 Automated Daily Evaluations** — GitHub Actions cron runs benchmarks every day at 6 AM UTC
- **📊 Multi-Model Support** — Evaluate Hermes-3 8B, 70B, and DeepHermes-3 simultaneously
- **🧩 Pluggable Benchmarks** — Add new benchmarks via simple YAML config or community templates
- **⚡ Async Execution** — Parallel API calls with aiohttp for maximum throughput
- **📈 Leaderboard Publishing** — Auto-generated leaderboards pushed to HuggingFace Hub
- **🛡️ Robust Error Handling** — Retries, rate limiting, and graceful degradation
- **🎨 Rich CLI Output** — Beautiful terminal output with progress bars and tables
- **🔌 OpenAI-Compatible API** — Works with any OpenAI-compatible endpoint

## Quickstart

```bash
# Clone the repository
git clone https://github.com/NousResearch/HermesEval.git
cd HermesEval

# Install dependencies
make install

# Configure environment
cp .env.example .env
# Edit .env with your API keys

# Run a quick evaluation
hermeseval run --model Hermes-3-Llama-3.1-8B --benchmark mmlu --samples 100
```

## Installation

### From source (recommended)

```bash
git clone https://github.com/NousResearch/HermesEval.git
cd HermesEval
pip install -e ".[dev]"
```

### From PyPI

```bash
pip install hermeseval
```

### Requirements

- Python 3.10+
- A valid Nous Research API key ([get one here](https://api.nousresearch.com))

## Usage

### CLI

```bash
# Run full evaluation suite
hermeseval run --all-models --all-benchmarks

# Run specific model + benchmark
hermeseval run --model Hermes-3-Llama-3.1-70B --benchmark hellaswag

# Generate leaderboard
hermeseval leaderboard --publish

# List available benchmarks
hermeseval benchmarks list

# Compare models
hermeseval compare Hermes-3-Llama-3.1-8B DeepHermes-3-Llama-3.1-8B --benchmark mmlu
```

### Python API

```python
from hermeseval import EvalPipeline, ModelConfig

# Configure models
models = [
    ModelConfig(name="Hermes-3-Llama-3.1-8B"),
    ModelConfig(name="Hermes-3-Llama-3.1-70B"),
    ModelConfig(name="DeepHermes-3-Llama-3.1-8B"),
]

# Run evaluation
pipeline = EvalPipeline(
    models=models,
    benchmarks=["mmlu", "hellaswag", "arc", "truthfulqa"],
    api_base="https://api.nousresearch.com/v1",
)

results = await pipeline.run()
results.to_leaderboard()
```

### Configuration

Create a `hermeseval.yaml` in your project root:

```yaml
api:
  base_url: https://api.nousresearch.com/v1
  max_concurrent: 10
  timeout: 120

models:
  - Hermes-3-Llama-3.1-8B
  - Hermes-3-Llama-3.1-70B
  - DeepHermes-3-Llama-3.1-8B

benchmarks:
  - name: mmlu
    samples: 1000
    categories: [stem, humanities, social_sciences]
  - name: hellaswag
    samples: 500
  - name: arc_challenge
    samples: all
```

## Supported Benchmarks

| Benchmark | Category | Metrics |
|-----------|----------|---------|
| MMLU | Knowledge | Accuracy |
| HellaSwag | Reasoning | Accuracy |
| ARC-Challenge | Science | Accuracy |
| TruthfulQA | Truthfulness | MC1, MC2 |
| GSM8K | Math | Exact Match |
| HumanEval | Code | pass@1, pass@10 |
| MT-Bench | Chat | GPT-4 Score |

## Roadmap

- [x] Core evaluation engine
- [x] OpenAI-compatible API integration
- [x] Daily automated evaluations via GitHub Actions
- [x] CLI with rich output
- [ ] Community benchmark submission system
- [ ] Interactive web dashboard
- [ ] Historical trend analysis and regression detection
- [ ] Multi-turn conversation benchmarks
- [ ] Tool-use and function-calling evaluations
- [ ] Fine-tuning impact tracking
- [ ] Integration with LM Evaluation Harness
- [ ] Custom metric plugins

## Contributing

We welcome contributions! See our [Contributing Guide](CONTRIBUTING.md) for details.

To submit a new benchmark, use the [New Benchmark template](https://github.com/NousResearch/HermesEval/issues/new?template=new_benchmark.yml).

## License

Apache 2.0 — see [LICENSE](LICENSE) for details.

---

<p align="center">
  Built with ❤️ by <a href="https://nousresearch.com">Nous Research</a> and the open-source community
</p>
