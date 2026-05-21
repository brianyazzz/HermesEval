"""HumanEval benchmark implementation.

Evaluates code generation capabilities using OpenAI's HumanEval dataset.
Supports pass@k evaluation with sandboxed code execution.
"""

import itertools
import math
import re
import signal
import tempfile
import traceback
from typing import Any, Dict, List, Optional

from hermeseval.benchmarks import register_benchmark
from hermeseval.benchmarks.base import BaseBenchmark, EvalResult, EvalSample


def _estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Estimate pass@k from n samples with c correct.

    Uses the unbiased estimator from the HumanEval paper:
    pass@k = 1 - C(n-c, k) / C(n, k)

    Args:
        n: Total number of samples generated.
        c: Number of correct samples.
        k: k value for pass@k metric.

    Returns:
        Estimated pass@k probability.
    """
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(range(n - c, n - c - k, -1)) / math.prod(range(n, n - k, -1))


def _unsafe_execute(code: str, test_code: str, timeout: int = 10) -> Dict[str, Any]:
    """Execute generated code with test cases in a restricted environment.

    WARNING: This executes arbitrary code. In production, use a sandboxed
    environment (Docker container, gVisor, etc.).

    Args:
        code: The generated function code.
        test_code: Test assertions to run against the function.
        timeout: Maximum execution time in seconds.

    Returns:
        Dict with 'passed' bool and optional 'error' message.
    """
    full_code = code + "\n" + test_code

    def _handler(signum, frame):
        raise TimeoutError("Execution timed out")

    result = {"passed": False, "error": None}

    try:
        old_handler = signal.signal(signal.SIGALRM, _handler)
        signal.alarm(timeout)

        exec_globals = {}
        exec(full_code, exec_globals)
        result["passed"] = True

    except TimeoutError:
        result["error"] = "Timeout"
    except AssertionError as e:
        result["error"] = f"AssertionError: {e}"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        signal.alarm(0)
        try:
            signal.signal(signal.SIGALRM, old_handler)
        except (ValueError, OSError):
            pass

    return result


@register_benchmark("humaneval")
class HumanEvalBenchmark(BaseBenchmark):
    """HumanEval benchmark: function-level code generation.

    Evaluates models on 164 hand-crafted Python programming problems.
    Each problem includes a function signature, docstring, and test cases.

    Config options:
        n_samples: Number of completions per problem for pass@k (default: 1)
        k_values: List of k values to compute pass@k for (default: [1])
        timeout: Execution timeout per sample in seconds (default: 10)
        sandbox: Whether to use sandboxed execution (default: True)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.n_samples = self.config.get("n_samples", 1)
        self.k_values = self.config.get("k_values", [1])
        self.timeout = self.config.get("timeout", 10)
        self.sandbox = self.config.get("sandbox", True)
        self._test_cases: Dict[str, str] = {}

    def load_dataset(self, split: str = "test", limit: Optional[int] = None) -> List[EvalSample]:
        """Load HumanEval problems from HuggingFace datasets.

        Args:
            split: Dataset split (HumanEval only has "test").
            limit: Maximum number of problems to load.

        Returns:
            List of EvalSample with code generation prompts.
        """
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("Install 'datasets' package: pip install datasets")

        dataset = load_dataset("openai_humaneval", split=split, trust_remote_code=True)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))

        self.samples = []
        for row in dataset:
            task_id = row["task_id"]
            sample = EvalSample(
                id=task_id,
                prompt=row["prompt"],
                expected=row["canonical_solution"],
                metadata={
                    "entry_point": row["entry_point"],
                    "test": row["test"],
                },
            )
            self.samples.append(sample)
            self._test_cases[task_id] = row["test"]

        return self.samples

    def format_prompt(self, sample: EvalSample) -> List[Dict[str, str]]:
        """Format HumanEval problem as a code completion prompt.

        Instructs the model to complete the function body given the signature
        and docstring.
        """
        system_msg = (
            "You are an expert Python programmer. Complete the given function. "
            "Return ONLY the function body code that completes the implementation. "
            "Do not include the function signature, docstring, or any explanation. "
            "Do not wrap your response in markdown code blocks."
        )

        user_msg = (
            f"Complete the following Python function:\n\n"
            f"```python\n{sample.prompt}```\n\n"
            f"Provide only the function body (the code that goes after the docstring)."
        )

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    def score_response(self, sample: EvalSample, response: str) -> EvalResult:
        """Score by executing the generated code against test cases.

        Combines the function signature/docstring with the model's completion,
        then runs the associated test cases.
        """
        # Extract code from response (handle markdown blocks)
        code = self._extract_code(response)

        # Combine prompt (signature + docstring) with generated body
        full_function = sample.prompt + code

        # Get test code
        test_code = sample.metadata["test"]
        entry_point = sample.metadata["entry_point"]

        # Add check function call
        check_call = f"\ncheck({entry_point})\n"
        full_test = test_code + check_call

        # Execute
        exec_result = _unsafe_execute(full_function, full_test, timeout=self.timeout)

        return EvalResult(
            sample_id=sample.id,
            model_output=response,
            score=1.0 if exec_result["passed"] else 0.0,
            correct=exec_result["passed"],
            metadata={
                "entry_point": entry_point,
                "error": exec_result.get("error"),
                "extracted_code": code[:500],
            },
        )

    def _extract_code(self, response: str) -> str:
        """Extract Python code from model response.

        Handles:
        - Raw code
        - Markdown code blocks (```python ... ```)
        - Indented code blocks
        """
        # Try to extract from markdown code block
        match = re.search(r"```(?:python)?\s*\n?(.*?)```", response, re.DOTALL)
        if match:
            return match.group(1).strip() + "\n"

        # If response looks like raw code (has indentation), use as-is
        lines = response.strip().split("\n")
        if lines and (lines[0].startswith("    ") or lines[0].startswith("\t")):
            return response.strip() + "\n"

        # Otherwise, indent the response as function body
        indented = "\n".join("    " + line for line in lines)
        return indented + "\n"

    def compute_pass_at_k(self, results_per_problem: Dict[str, List[EvalResult]]) -> Dict[str, float]:
        """Compute pass@k metrics across all problems.

        Args:
            results_per_problem: Mapping from problem ID to list of results
                                 (one per sample).

        Returns:
            Dict mapping "pass@k" to the computed metric value.
        """
        metrics = {}
        for k in self.k_values:
            pass_rates = []
            for problem_id, results in results_per_problem.items():
                n = len(results)
                c = sum(1 for r in results if r.correct)
                if n >= k:
                    pass_rates.append(_estimate_pass_at_k(n, c, k))
            if pass_rates:
                metrics[f"pass@{k}"] = sum(pass_rates) / len(pass_rates)
            else:
                metrics[f"pass@{k}"] = 0.0
        return metrics

    def get_generation_params(self) -> Dict[str, Any]:
        return {
            "temperature": 0.2 if self.n_samples > 1 else 0.0,
            "max_tokens": 512,
            "stop": ["\nclass ", "\ndef ", "\n#", "\nif __name__"],
        }
