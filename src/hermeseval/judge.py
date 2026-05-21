"""Model-as-judge pipeline — uses Hermes to judge Hermes outputs."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from hermeseval.benchmarks import EvalResult
from hermeseval.client import NousClient
from hermeseval.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Judge prompt templates
SINGLE_TURN_JUDGE_PROMPT = """You are an expert evaluator. Please assess the quality of the following AI assistant response.

## Evaluation Criteria
- Helpfulness: Does the response address the user's request effectively?
- Accuracy: Is the information provided correct and reliable?
- Depth: Does the response provide sufficient detail and insight?
- Clarity: Is the response well-organized and easy to understand?
- Creativity: For creative tasks, does the response show originality?

## User Question
{question}

## Assistant Response
{response}

## Instructions
Rate the response on a scale of 1-10, where:
- 1-3: Poor (incorrect, unhelpful, or off-topic)
- 4-5: Below average (partially addresses the question but has significant issues)
- 6-7: Good (addresses the question adequately with minor issues)
- 8-9: Very good (comprehensive, accurate, and well-structured)
- 10: Excellent (exceptional quality, insightful, and thorough)

Provide your rating in the following format:
REASONING: <brief explanation of your assessment>
SCORE: <number from 1-10>"""

PAIRWISE_JUDGE_PROMPT = """You are an expert evaluator comparing two AI assistant responses.

## User Question
{question}

## Response A
{response_a}

## Response B
{response_b}

## Instructions
Compare the two responses and determine which is better. Consider:
- Helpfulness and relevance
- Accuracy of information
- Depth and completeness
- Clarity and organization

Provide your verdict in the following format:
REASONING: <brief explanation>
VERDICT: A_BETTER | B_BETTER | TIE"""

REFERENCE_JUDGE_PROMPT = """You are an expert evaluator. Compare the AI assistant's response against the reference answer.

## User Question
{question}

## Reference Answer
{reference}

## Assistant Response
{response}

## Instructions
Rate how well the assistant's response matches the quality and correctness of the reference answer.
The response doesn't need to be identical, but should convey the same key information correctly.

Rate on a scale of 1-10:
REASONING: <brief explanation>
SCORE: <number from 1-10>"""


@dataclass
class JudgeVerdict:
    """Result from the judge pipeline."""

    sample_id: str
    model_id: str
    judge_model: str
    score: float  # 1-10 normalized to 0-1
    raw_score: int  # 1-10
    reasoning: str
    tokens_used: int
    round_scores: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class JudgePipeline:
    """Model-as-judge evaluation pipeline.

    Uses a strong Hermes model (typically 70B) to evaluate outputs from
    all model variants. Supports single-turn scoring, pairwise comparison,
    and reference-based evaluation.
    """

    def __init__(
        self,
        client: NousClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or NousClient(self.settings)
        self.judge_model = self.settings.judge_model
        self.num_rounds = self.settings.judge_num_rounds

    async def judge_single(
        self,
        question: str,
        response: str,
        sample_id: str = "",
        model_id: str = "",
        reference: str | None = None,
    ) -> JudgeVerdict:
        """Judge a single response using the model-as-judge approach.

        Runs multiple judging rounds and takes the median score for robustness.
        """
        round_scores: list[int] = []
        total_tokens = 0
        last_reasoning = ""

        for round_num in range(self.num_rounds):
            if reference:
                prompt = REFERENCE_JUDGE_PROMPT.format(
                    question=question,
                    reference=reference,
                    response=response,
                )
            else:
                prompt = SINGLE_TURN_JUDGE_PROMPT.format(
                    question=question,
                    response=response,
                )

            messages = [
                {
                    "role": "system",
                    "content": "You are a fair and rigorous evaluator. Assess responses objectively.",
                },
                {"role": "user", "content": prompt},
            ]

            # Vary temperature slightly across rounds for diversity
            temperature = 0.1 + (round_num * 0.1)

            result = await self.client.complete(
                messages=messages,
                model=self.judge_model,
                temperature=temperature,
                max_tokens=512,
            )

            total_tokens += result.usage.total_tokens
            score = self._extract_score(result.content)
            reasoning = self._extract_reasoning(result.content)

            if score is not None:
                round_scores.append(score)
                last_reasoning = reasoning

        # Use median score for robustness
        if round_scores:
            round_scores.sort()
            median_score = round_scores[len(round_scores) // 2]
        else:
            median_score = 5  # Default middle score if all rounds failed

        return JudgeVerdict(
            sample_id=sample_id,
            model_id=model_id,
            judge_model=self.judge_model,
            score=median_score / 10.0,
            raw_score=median_score,
            reasoning=last_reasoning,
            tokens_used=total_tokens,
            round_scores=round_scores,
        )

    async def judge_pairwise(
        self,
        question: str,
        response_a: str,
        response_b: str,
        model_a: str = "",
        model_b: str = "",
    ) -> dict[str, Any]:
        """Compare two responses head-to-head.

        Returns verdict indicating which response is better.
        """
        # Run in both orders to reduce position bias
        verdicts = []

        for order in ["AB", "BA"]:
            if order == "AB":
                ra, rb = response_a, response_b
            else:
                ra, rb = response_b, response_a

            prompt = PAIRWISE_JUDGE_PROMPT.format(
                question=question,
                response_a=ra,
                response_b=rb,
            )

            messages = [
                {
                    "role": "system",
                    "content": "You are a fair evaluator. Compare responses objectively without position bias.",
                },
                {"role": "user", "content": prompt},
            ]

            result = await self.client.complete(
                messages=messages,
                model=self.judge_model,
                temperature=0.1,
                max_tokens=512,
            )

            verdict = self._extract_verdict(result.content)
            # Flip verdict if we swapped order
            if order == "BA":
                if verdict == "A_BETTER":
                    verdict = "B_BETTER"
                elif verdict == "B_BETTER":
                    verdict = "A_BETTER"

            verdicts.append(verdict)

        # Determine final verdict
        a_wins = verdicts.count("A_BETTER")
        b_wins = verdicts.count("B_BETTER")

        if a_wins > b_wins:
            final_verdict = "A_BETTER"
        elif b_wins > a_wins:
            final_verdict = "B_BETTER"
        else:
            final_verdict = "TIE"

        return {
            "verdict": final_verdict,
            "model_a": model_a,
            "model_b": model_b,
            "round_verdicts": verdicts,
        }

    async def judge_batch(
        self,
        eval_results: list[EvalResult],
        questions: dict[str, str],
        references: dict[str, str] | None = None,
    ) -> list[JudgeVerdict]:
        """Judge a batch of evaluation results concurrently."""
        tasks = []
        for result in eval_results:
            question = questions.get(result.sample_id, "")
            reference = references.get(result.sample_id) if references else None

            tasks.append(
                self.judge_single(
                    question=question,
                    response=result.model_output,
                    sample_id=result.sample_id,
                    model_id=result.model_id,
                    reference=reference,
                )
            )

        return await asyncio.gather(*tasks)

    def _extract_score(self, text: str) -> int | None:
        """Extract numeric score from judge output."""
        import re

        # Look for SCORE: X pattern
        match = re.search(r"SCORE:\s*(\d+)", text, re.IGNORECASE)
        if match:
            score = int(match.group(1))
            return max(1, min(10, score))  # Clamp to 1-10

        # Look for any standalone number 1-10
        match = re.search(r"\b(\d+)/10\b", text)
        if match:
            score = int(match.group(1))
            return max(1, min(10, score))

        return None

    def _extract_reasoning(self, text: str) -> str:
        """Extract reasoning from judge output."""
        import re

        match = re.search(r"REASONING:\s*(.+?)(?=SCORE:|$)", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return text.strip()[:500]

    def _extract_verdict(self, text: str) -> str:
        """Extract pairwise verdict from judge output."""
        import re

        match = re.search(r"VERDICT:\s*(A_BETTER|B_BETTER|TIE)", text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

        # Heuristic fallback
        text_lower = text.lower()
        if "response a is better" in text_lower or "a is better" in text_lower:
            return "A_BETTER"
        elif "response b is better" in text_lower or "b is better" in text_lower:
            return "B_BETTER"
        return "TIE"

    async def close(self) -> None:
        """Clean up resources."""
        await self.client.close()
