# Token Usage Plan — 100T Over 12 Months

## Executive Summary

This document details how HermesEval will consume approximately **100 trillion tokens** over a 12-month grant period through continuous evaluation, synthetic data generation, and community-driven benchmarking.

## Token Consumption Breakdown

### 1. Daily Evaluation Pipeline (~15% of total)

| Component | Calculation | Daily Tokens |
|-----------|-------------|-------------|
| Benchmarks (50 tasks) | 50 × 1,000 samples × 4 models × 2,048 avg tokens | 409.6B |
| Few-shot prompts | 50 × 1,000 × 4 × 1,024 context | 204.8B |
| **Daily Eval Subtotal** | | **~614B/day** |

Monthly: 614B × 30 = **18.4T/month**
Annual: 18.4T × 12 = **~15T (15% of budget)**

### 2. Model-as-Judge Pipeline (~20% of total)

Every evaluation output is scored by a judge model:

| Component | Calculation | Daily Tokens |
|-----------|-------------|-------------|
| Judge prompts | 200,000 outputs/day × 4,096 tokens (output + criteria) | 819.2B |
| Multi-criteria scoring | 200,000 × 3 criteria × 1,024 tokens | 614.4B |
| Pairwise comparisons | 100,000 pairs × 4,096 tokens | 409.6B |
| **Daily Judge Subtotal** | | **~1.8T/day** |

Monthly: 1.8T × 30 = **~55T/month** (scaled up over time)
Annual (avg): **~20T (20% of budget)**

### 3. Synthetic Data Generation (~55% of total)

The largest token consumer. For every failure identified:
- Generate 10 variations of the failed prompt
- Generate 5 correct solutions per variation
- Generate 3 incorrect solutions for contrastive learning
- Judge all synthetic outputs

| Component | Calculation | Daily Tokens |
|-----------|-------------|-------------|
| Failure analysis | 50,000 failures/day × 2,048 tokens | 102.4B |
| Variation generation | 50,000 × 10 variations × 2,048 tokens | 1.02T |
| Solution generation | 500,000 × 8 solutions × 4,096 tokens | 16.4T |
| Quality filtering | 4,000,000 × 1,024 judge tokens | 4.1T |
| **Daily Synthetic Subtotal** | | **~21.6T/day** |

Note: Synthetic generation scales up over months as more failures accumulate.

Monthly (at scale): **~55T/month** (months 7-12)
Annual (ramped): **~55T (55% of budget)**

### 4. Community Evaluations (~10% of total)

| Component | Calculation | Monthly Tokens |
|-----------|-------------|---------------|
| Community benchmarks | 100 submissions × 500 samples × 4 models × 4,096 tokens | 819.2B |
| Custom judge criteria | 200,000 × 2,048 tokens | 409.6B |
| Result generation | 200,000 × 1,024 tokens | 204.8B |
| **Monthly Community Subtotal** | | **~1.4T/month** |

Annual: **~10T (10% of budget)**

## Monthly Projection

| Month | Eval | Judge | Synthetic | Community | Total |
|-------|------|-------|-----------|-----------|-------|
| 1 | 2T | 1T | 0.5T | 0.2T | 3.7T |
| 2 | 3T | 2T | 2T | 0.5T | 7.5T |
| 3 | 4T | 3T | 5T | 0.8T | 12.8T |
| 4 | 4T | 3.5T | 8T | 1T | 16.5T |
| 5 | 4.5T | 4T | 10T | 1T | 19.5T |
| 6 | 5T | 4T | 12T | 1.2T | 22.2T |
| 7 | 5T | 4.5T | 15T | 1.2T | 25.7T |
| 8 | 5T | 5T | 18T | 1.5T | 29.5T |
| 9 | 5T | 5T | 20T | 1.5T | 31.5T |
| 10 | 5T | 5T | 22T | 1.5T | 33.5T |
| 11 | 5T | 5T | 25T | 1.5T | 36.5T |
| 12 | 5T | 5T | 28T | 1.5T | 39.5T |
| **TOTAL** | **52.5T** | **47T** | **165.5T** | **12.4T** | **~100T** |

*Note: Synthetic generation ramps aggressively as failure corpus grows.*

## Token Efficiency Measures

1. **Caching**: Identical prompts are cached to avoid redundant API calls
2. **Batching**: Requests are batched for optimal throughput
3. **Progressive sampling**: Start with small samples, scale up for promising benchmarks
4. **Failure deduplication**: Similar failures are grouped before synthetic generation

## Output Deliverables (from 100T tokens)

| Deliverable | Estimated Size |
|-------------|---------------|
| Evaluation results | 500M+ scored outputs |
| Synthetic training data | 50M+ high-quality examples |
| Community benchmark results | 10K+ custom evaluations |
| Published HF datasets | 20+ datasets |
| Leaderboard updates | Daily for 365 days |
| Quarterly reports | 4 detailed reports |

## Risk Mitigation

- **Underutilization**: Synthetic pipeline can scale up generation multiplier
- **Rate limits**: Parallel workers respect 10K req/min, queue overflow
- **Model updates**: Pipeline adapts to new model releases automatically
- **Budget tracking**: Real-time dashboard prevents overshoot
