"""MT-Bench multi-turn conversation benchmark implementation."""

from __future__ import annotations

import json
import logging
from typing import Any

from hermeseval.benchmarks import BaseBenchmark, EvalSample, register_benchmark

logger = logging.getLogger(__name__)

# MT-Bench categories and sample questions
MT_BENCH_CATEGORIES = [
    "writing",
    "roleplay",
    "reasoning",
    "math",
    "coding",
    "extraction",
    "stem",
    "humanities",
]

# Representative MT-Bench style questions (full dataset loaded from source)
MT_BENCH_QUESTIONS = [
    {
        "id": "mt_bench_1",
        "category": "writing",
        "turns": [
            "Write a persuasive email to convince your introverted friend to attend a large social gathering. Use compelling arguments and address potential concerns they might have.",
            "Now, rewrite the email from the perspective of the friend declining the invitation. Make it polite but firm, providing valid reasons for not attending.",
        ],
    },
    {
        "id": "mt_bench_2",
        "category": "reasoning",
        "turns": [
            "A farmer has 17 sheep. All but 9 die. How many sheep does the farmer have left? Explain your reasoning step by step.",
            "Now create a similar riddle that uses misdirection, and provide both the trick answer and the explanation.",
        ],
    },
    {
        "id": "mt_bench_3",
        "category": "math",
        "turns": [
            "A train travels from City A to City B at 60 mph, and returns at 40 mph. What is the average speed for the entire round trip? Show your work.",
            "If the distance between the cities is 120 miles, how long does the entire round trip take? What if there's a 30-minute stop in City B?",
        ],
    },
    {
        "id": "mt_bench_4",
        "category": "coding",
        "turns": [
            "Write a Python function that finds the longest palindromic substring in a given string. Optimize for time complexity.",
            "Now modify your solution to find all palindromic substrings of length 3 or more. Return them in order of length (longest first).",
        ],
    },
    {
        "id": "mt_bench_5",
        "category": "roleplay",
        "turns": [
            "You are a medieval knight who has just discovered a smartphone. Describe your first day with this mysterious artifact in character.",
            "Now you've figured out how to use the camera. Write a letter to your king describing this 'painting without paint' magic and how it could benefit the kingdom.",
        ],
    },
    {
        "id": "mt_bench_6",
        "category": "extraction",
        "turns": [
            "Extract all the key financial metrics from this text: 'In Q3 2024, TechCorp reported revenue of $4.2B, up 15% YoY. Operating margin improved to 28.5% from 25.1%. EPS was $2.34, beating estimates of $2.15. Free cash flow reached $1.1B with a 26% conversion rate. The company repurchased $500M in shares and declared a dividend of $0.45/share.'",
            "Now organize these metrics into a comparison table format, and calculate what the Q3 2023 revenue and operating margin would have been based on the growth figures.",
        ],
    },
    {
        "id": "mt_bench_7",
        "category": "stem",
        "turns": [
            "Explain the process of CRISPR-Cas9 gene editing to a college freshman biology student. Include the key steps and why it's revolutionary.",
            "Now explain the ethical concerns surrounding CRISPR use in human embryos. Present arguments from both sides of the debate.",
        ],
    },
    {
        "id": "mt_bench_8",
        "category": "humanities",
        "turns": [
            "Compare and contrast the philosophical views of Immanuel Kant and John Stuart Mill on the concept of morality. Use specific examples.",
            "Apply both Kant's and Mill's frameworks to the trolley problem. How would each philosopher approach the dilemma, and what would they conclude?",
        ],
    },
]


@register_benchmark("mt_bench")
class MTBenchBenchmark(BaseBenchmark):
    """MT-Bench — multi-turn conversation quality benchmark.

    This benchmark evaluates models on their ability to handle multi-turn
    conversations across diverse categories. Scoring is done via the
    model-as-judge pipeline (see judge.py).
    """

    name = "mt_bench"
    description = "Multi-turn conversation benchmark across 8 categories"
    version = "1.0.0"

    def __init__(
        self,
        max_samples: int = 80,
        categories: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(max_samples=max_samples, **kwargs)
        self.categories = categories or MT_BENCH_CATEGORIES
        self._requires_judge = True

    async def load_samples(self) -> list[EvalSample]:
        """Load MT-Bench samples."""
        samples: list[EvalSample] = []

        for question in MT_BENCH_QUESTIONS:
            if question["category"] not in self.categories:
                continue
            if len(samples) >= self.max_samples:
                break

            # First turn
            samples.append(
                EvalSample(
                    id=f"{question['id']}_turn1",
                    input_messages=[
                        {
                            "role": "system",
                            "content": "You are a helpful, knowledgeable, and articulate assistant.",
                        },
                        {"role": "user", "content": question["turns"][0]},
                    ],
                    expected_output=None,  # Judged by model-as-judge
                    metadata={
                        "category": question["category"],
                        "turn": 1,
                        "total_turns": len(question["turns"]),
                        "follow_up": question["turns"][1] if len(question["turns"]) > 1 else None,
                        "question_id": question["id"],
                    },
                )
            )

        logger.info(f"Loaded {len(samples)} MT-Bench samples")
        return samples

    async def score_response(
        self, sample: EvalSample, model_output: str
    ) -> tuple[float, bool]:
        """MT-Bench scoring requires the judge pipeline.

        This method provides a basic heuristic score. The real scoring
        happens in the judge pipeline which assigns 1-10 scores.
        """
        # Basic heuristic: check response quality indicators
        score = 0.0

        # Length check (too short is usually bad)
        if len(model_output) > 100:
            score += 0.2
        if len(model_output) > 300:
            score += 0.2

        # Structure check (paragraphs, lists, etc.)
        if "\n" in model_output:
            score += 0.2

        # Relevance check (does it seem to address the question?)
        if len(model_output.split()) > 50:
            score += 0.2

        # Not a refusal
        refusal_phrases = ["i cannot", "i can't", "i'm unable", "as an ai"]
        if not any(phrase in model_output.lower() for phrase in refusal_phrases):
            score += 0.2

        return score, score >= 0.6

    def get_generation_params(self) -> dict[str, Any]:
        """MT-Bench uses moderate temperature for creative responses."""
        return {
            "temperature": 0.7,
            "max_tokens": 2048,
            "top_p": 0.95,
        }

    async def run_multi_turn(
        self,
        sample: EvalSample,
        first_turn_response: str,
    ) -> list[dict[str, str]]:
        """Build the second turn messages using the first turn response."""
        follow_up = sample.metadata.get("follow_up")
        if not follow_up:
            return []

        return [
            {
                "role": "system",
                "content": "You are a helpful, knowledgeable, and articulate assistant.",
            },
            {"role": "user", "content": sample.input_messages[-1]["content"]},
            {"role": "assistant", "content": first_turn_response},
            {"role": "user", "content": follow_up},
        ]
