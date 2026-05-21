"""MMLU (Massive Multitask Language Understanding) benchmark implementation.

Evaluates models on 57 subjects across STEM, humanities, social sciences, and more.
Uses few-shot prompting with multiple-choice answer extraction.
"""

import re
from typing import Any, Dict, List, Optional

from hermeseval.benchmarks import register_benchmark
from hermeseval.benchmarks.base import BaseBenchmark, EvalResult, EvalSample

MMLU_SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology",
    "high_school_statistics", "high_school_us_history",
    "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies",
    "machine_learning", "management", "marketing", "medical_genetics",
    "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
    "philosophy", "prehistory", "professional_accounting",
    "professional_law", "professional_medicine", "professional_psychology",
    "public_relations", "security_studies", "sociology", "us_foreign_policy",
    "virology", "world_religions",
]

ANSWER_CHOICES = ["A", "B", "C", "D"]


def _format_subject(subject: str) -> str:
    """Convert subject slug to human-readable name."""
    return subject.replace("_", " ").title()


@register_benchmark("mmlu")
class MMLUBenchmark(BaseBenchmark):
    """MMLU benchmark: 57-subject multiple-choice evaluation.

    Config options:
        subjects: List of subjects to evaluate (default: all 57)
        n_few_shot: Number of few-shot examples (default: 5)
        dataset_name: HuggingFace dataset identifier (default: "cais/mmlu")
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.subjects = self.config.get("subjects", MMLU_SUBJECTS)
        self.n_few_shot = self.config.get("n_few_shot", 5)
        self.dataset_name = self.config.get("dataset_name", "cais/mmlu")
        self._few_shot_examples: Dict[str, List[Dict]] = {}

    def load_dataset(self, split: str = "test", limit: Optional[int] = None) -> List[EvalSample]:
        """Load MMLU samples from HuggingFace datasets.

        Args:
            split: Dataset split ("test", "validation", "dev").
            limit: Max samples per subject (None for all).

        Returns:
            List of EvalSample with multiple-choice questions.
        """
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "Install 'datasets' package: pip install datasets"
            )

        self.samples = []
        for subject in self.subjects:
            # Load few-shot examples from dev/validation split
            if self.n_few_shot > 0:
                dev_data = load_dataset(
                    self.dataset_name, subject, split="dev", trust_remote_code=True
                )
                self._few_shot_examples[subject] = [
                    {
                        "question": row["question"],
                        "choices": row["choices"],
                        "answer": ANSWER_CHOICES[row["answer"]],
                    }
                    for row in dev_data.select(range(min(self.n_few_shot, len(dev_data))))
                ]

            # Load test samples
            dataset = load_dataset(
                self.dataset_name, subject, split=split, trust_remote_code=True
            )
            if limit:
                dataset = dataset.select(range(min(limit, len(dataset))))

            for idx, row in enumerate(dataset):
                choices_text = "\n".join(
                    f"{letter}. {choice}"
                    for letter, choice in zip(ANSWER_CHOICES, row["choices"])
                )
                sample = EvalSample(
                    id=f"mmlu_{subject}_{idx}",
                    prompt=f"{row['question']}\n{choices_text}",
                    expected=ANSWER_CHOICES[row["answer"]],
                    metadata={
                        "subject": subject,
                        "choices": row["choices"],
                    },
                )
                self.samples.append(sample)

        return self.samples

    def format_prompt(self, sample: EvalSample) -> List[Dict[str, str]]:
        """Format MMLU sample with few-shot examples.

        Uses a system prompt establishing the task, followed by few-shot
        demonstrations, then the actual question.
        """
        subject = sample.metadata["subject"]
        subject_name = _format_subject(subject)

        system_msg = (
            f"You are an expert in {subject_name}. Answer the following multiple-choice "
            f"question by responding with only the letter (A, B, C, or D) of the correct answer."
        )

        # Build few-shot examples
        few_shot_text = ""
        if subject in self._few_shot_examples:
            for ex in self._few_shot_examples[subject]:
                choices_text = "\n".join(
                    f"{letter}. {choice}"
                    for letter, choice in zip(ANSWER_CHOICES, ex["choices"])
                )
                few_shot_text += f"Question: {ex['question']}\n{choices_text}\nAnswer: {ex['answer']}\n\n"

        user_content = ""
        if few_shot_text:
            user_content += few_shot_text
        user_content += f"Question: {sample.prompt}\nAnswer:"

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
        ]

    def score_response(self, sample: EvalSample, response: str) -> EvalResult:
        """Score by extracting the answer letter from the response.

        Handles various response formats:
        - Just the letter: "A"
        - Letter with period: "A."
        - "The answer is A"
        - Parenthesized: "(A)"
        """
        extracted = self._extract_answer(response)
        correct = extracted == sample.expected

        return EvalResult(
            sample_id=sample.id,
            model_output=response,
            score=1.0 if correct else 0.0,
            correct=correct,
            metadata={
                "expected": sample.expected,
                "extracted": extracted,
                "subject": sample.metadata["subject"],
            },
        )

    def _extract_answer(self, response: str) -> Optional[str]:
        """Extract answer letter from model response."""
        response = response.strip()

        # Direct single letter
        if response.upper() in ANSWER_CHOICES:
            return response.upper()

        # "The answer is X" pattern
        match = re.search(r"(?:the answer is|answer:)\s*([A-D])", response, re.IGNORECASE)
        if match:
            return match.group(1).upper()

        # Parenthesized letter
        match = re.search(r"\(([A-D])\)", response)
        if match:
            return match.group(1).upper()

        # First letter in response that's A-D
        match = re.search(r"\b([A-D])\b", response)
        if match:
            return match.group(1).upper()

        return None

    def get_generation_params(self) -> Dict[str, Any]:
        return {
            "temperature": 0.0,
            "max_tokens": 32,
        }
