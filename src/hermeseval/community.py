"""Community benchmark submission handler.

Fetches GitHub issues with the benchmark template, parses them into
evaluation tasks, validates format, and queues them for execution.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


@dataclass
class CommunityBenchmark:
    """A community-submitted benchmark task."""
    issue_number: int
    title: str
    author: str
    description: str
    prompt_template: str
    expected_format: str
    samples: list[dict] = field(default_factory=list)
    scoring_criteria: str = "accuracy"
    validated: bool = False


class CommunityHandler:
    """Handles community benchmark submissions from GitHub issues."""

    ISSUE_LABEL = "new-benchmark"
    REPO = "brianyazzz/HermesEval"

    def __init__(self, github_token: str):
        self.github_token = github_token
        self.base_url = f"https://api.github.com/repos/{self.REPO}"
        self._headers = {
            "Authorization": f"Bearer {github_token}",
            "Accept": "application/vnd.github.v3+json",
        }

    async def fetch_submissions(self) -> list[CommunityBenchmark]:
        """Fetch open issues with the new-benchmark label."""
        url = f"{self.base_url}/issues"
        params = {"labels": self.ISSUE_LABEL, "state": "open", "per_page": 50}

        async with aiohttp.ClientSession(headers=self._headers) as session:
            async with session.get(url, params=params) as resp:
                if resp.status != 200:
                    logger.error(f"GitHub API error: {resp.status}")
                    return []
                issues = await resp.json()

        benchmarks = []
        for issue in issues:
            parsed = self._parse_issue(issue)
            if parsed:
                benchmarks.append(parsed)
            else:
                logger.warning(f"Could not parse issue #{issue['number']}: {issue['title']}")

        logger.info(f"Fetched {len(benchmarks)} community benchmarks from {len(issues)} issues")
        return benchmarks

    def _parse_issue(self, issue: dict) -> Optional[CommunityBenchmark]:
        """Parse a GitHub issue into a CommunityBenchmark."""
        body = issue.get("body", "") or ""

        # Extract sections from issue template
        prompt_template = self._extract_section(body, "Prompt Template")
        expected_format = self._extract_section(body, "Expected Output Format")
        description = self._extract_section(body, "Description")
        scoring = self._extract_section(body, "Scoring Criteria")
        samples_raw = self._extract_section(body, "Sample Data")

        if not prompt_template:
            return None

        samples = self._parse_samples(samples_raw)

        return CommunityBenchmark(
            issue_number=issue["number"],
            title=issue["title"],
            author=issue["user"]["login"],
            description=description or issue["title"],
            prompt_template=prompt_template,
            expected_format=expected_format or "free-form",
            samples=samples,
            scoring_criteria=scoring or "accuracy",
        )

    def _extract_section(self, body: str, header: str) -> str:
        """Extract content under a markdown header."""
        pattern = rf"###?\s*{re.escape(header)}\s*
(.*?)(?=
###?\s|\Z)"
        match = re.search(pattern, body, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return ""

    def _parse_samples(self, raw: str) -> list[dict]:
        """Parse sample data from markdown code blocks."""
        import json
        samples = []
        code_blocks = re.findall(r"```(?:json)?\s*
(.*?)
```", raw, re.DOTALL)
        for block in code_blocks:
            try:
                data = json.loads(block)
                if isinstance(data, list):
                    samples.extend(data)
                else:
                    samples.append(data)
            except json.JSONDecodeError:
                continue
        return samples

    async def validate_benchmark(self, benchmark: CommunityBenchmark) -> tuple[bool, str]:
        """Validate a community benchmark before execution."""
        errors = []

        if not benchmark.prompt_template:
            errors.append("Missing prompt template")
        if len(benchmark.samples) < 3:
            errors.append(f"Need at least 3 samples, got {len(benchmark.samples)}")
        if "{input}" not in benchmark.prompt_template:
            errors.append("Prompt template must contain {input} placeholder")

        if errors:
            return False, "; ".join(errors)

        benchmark.validated = True
        return True, "OK"

    async def post_result_comment(self, issue_number: int, results: dict):
        """Post evaluation results back to the GitHub issue."""
        body = f"""## Evaluation Results \n\n
| Model | Score | Tokens Used |
|-------|-------|-------------|
"""
        for model, data in results.items():
            body += f"| {model} | {data['score']:.3f} | {data['tokens']:,} |\n"

        body += f"\n\n*Evaluated on {results.get('timestamp', 'N/A')}*"

        url = f"{self.base_url}/issues/{issue_number}/comments"
        async with aiohttp.ClientSession(headers=self._headers) as session:
            async with session.post(url, json={"body": body}) as resp:
                if resp.status == 201:
                    logger.info(f"Posted results to issue #{issue_number}")
                else:
                    logger.error(f"Failed to post comment: {resp.status}")
