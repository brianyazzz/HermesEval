# HermesEval Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        HermesEval Pipeline                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌──────────┐    ┌───────────┐    ┌────────────┐                │
│  │Scheduler │───▶│ Evaluator │───▶│ Benchmarks │                │
│  │(cron)    │    │(orchestr.)│    │(MMLU,GSM8K)│                │
│  └──────────┘    └─────┬─────┘    └──────┬─────┘                │
│                         │                  │                      │
│                         ▼                  ▼                      │
│                  ┌────────────┐    ┌────────────┐                │
│                  │   Judge    │    │Nous API    │                │
│                  │(model-as-  │◀──▶│Client      │                │
│                  │ judge)     │    │(async,retry)│               │
│                  └──────┬─────┘    └────────────┘                │
│                         │                                         │
│                         ▼                                         │
│  ┌──────────┐    ┌────────────┐    ┌────────────┐              │
│  │Community │───▶│ Synthetic  │───▶│Leaderboard │              │
│  │(GitHub   │    │ Data Gen   │    │(HF publish)│              │
│  │ issues)  │    └────────────┘    └────────────┘              │
│  └──────────┘                                                    │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Scheduler (`scheduler.py`)
- Manages evaluation cadence via cron expressions
- **Daily**: Quick eval (subset of benchmarks, 100 samples each)
- **Weekly**: Full eval (all benchmarks, 1000+ samples)
- **Monthly**: Synthetic data generation from accumulated failures

### 2. Evaluator (`evaluator.py`)
- Central orchestrator for all evaluation runs
- Parallel execution across models and benchmarks
- Token budget management and rate limiting
- Result aggregation and persistence

### 3. Benchmarks (`benchmarks/`)
- Modular benchmark implementations with shared base class
- Built-in: MMLU, HumanEval, GSM8K, MT-Bench
- Custom: Community-submitted via GitHub issues
- Each benchmark handles: data loading, prompt formatting, scoring

### 4. Nous API Client (`client.py`)
- Async wrapper around OpenAI-compatible API
- Automatic retry with exponential backoff
- Token counting and rate limit management
- Connection pooling for high throughput

### 5. Judge Pipeline (`judge.py`)
- Uses Hermes models to evaluate other model outputs
- Multi-criteria scoring: correctness, helpfulness, safety, coherence
- Pairwise comparison mode for model ranking
- Calibration against human judgments

### 6. Synthetic Data Generator (`synthetic.py`)
- Identifies failure patterns from evaluation results
- Generates variations of failed examples
- Creates targeted training datasets
- Publishes to HuggingFace for community use
- **This is the primary token consumer** (~60% of total budget)

### 7. Leaderboard (`leaderboard.py`)
- Aggregates results across all evaluations
- Generates markdown tables and visualizations
- Publishes to HuggingFace datasets
- Tracks model performance over time

### 8. Community Handler (`community.py`)
- Monitors GitHub issues for new benchmark submissions
- Validates submission format and data quality
- Queues validated benchmarks for evaluation
- Posts results back to issues

## Data Flow

```
Input Sources          Processing              Output
─────────────         ──────────              ──────
HF Datasets    ──┐
                  ├──▶ Evaluator ──▶ Results DB ──▶ Leaderboard (HF)
Custom YAML    ──┘         │
                           ▼
                      Judge Pipeline ──▶ Scored Results
                           │
                           ▼
                    Failure Analysis ──▶ Synthetic Data (HF)
                           │
                           ▼
                    Token Metrics ──▶ Usage Dashboard
```

## Scaling Strategy

| Phase | Duration | Daily Tokens | Focus |
|-------|----------|-------------|-------|
| 1 | Month 1-2 | ~50B/day | Core benchmarks, pipeline validation |
| 2 | Month 3-6 | ~200B/day | Full benchmark suite + synthetic gen |
| 3 | Month 7-12 | ~500B/day | Community evals + massive synthetic data |

## Technology Stack

- **Language**: Python 3.10+
- **Async**: asyncio + aiohttp
- **API**: OpenAI SDK (compatible with Nous API)
- **Data**: HuggingFace datasets + pandas
- **Config**: Pydantic settings
- **Testing**: pytest + pytest-asyncio
- **CI/CD**: GitHub Actions
- **Publishing**: HuggingFace Hub
