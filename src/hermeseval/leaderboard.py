"""Leaderboard generation and HuggingFace dataset publishing."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, create_repo

from hermeseval.benchmarks import BenchmarkResult
from hermeseval.config import Settings, get_settings
from hermeseval.metrics import MetricsCollector

logger = logging.getLogger(__name__)


@dataclass
class LeaderboardEntry:
    """A single entry in the leaderboard."""

    model_id: str
    model_name: str
    overall_score: float
    benchmark_scores: dict[str, float]
    total_tokens_consumed: int
    last_evaluated: str
    num_evaluations: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Leaderboard:
    """Complete leaderboard state."""

    entries: list[LeaderboardEntry]
    last_updated: str
    total_evaluations: int
    total_tokens: int
    benchmarks_included: list[str]


class LeaderboardGenerator:
    """Generates and publishes the HermesEval leaderboard.

    Aggregates evaluation results across all models and benchmarks,
    computes rankings, and publishes to HuggingFace datasets.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.metrics = metrics or MetricsCollector(self.settings)
        self._results_dir = self.settings.results_dir
        self._results_dir.mkdir(parents=True, exist_ok=True)

    async def generate_leaderboard(
        self,
        results: dict[str, dict[str, BenchmarkResult]] | None = None,
        days: int = 30,
    ) -> Leaderboard:
        """Generate the leaderboard from evaluation results.

        Args:
            results: Direct results dict (model_id -> benchmark -> result).
                    If None, loads from metrics database.
            days: Number of days to include in historical data.

        Returns:
            Leaderboard object with ranked entries.
        """
        if results:
            entries = self._entries_from_results(results)
        else:
            entries = await self._entries_from_metrics(days)

        # Sort by overall score descending
        entries.sort(key=lambda e: e.overall_score, reverse=True)

        # Collect all benchmarks
        all_benchmarks = set()
        for entry in entries:
            all_benchmarks.update(entry.benchmark_scores.keys())

        leaderboard = Leaderboard(
            entries=entries,
            last_updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            total_evaluations=sum(e.num_evaluations for e in entries),
            total_tokens=sum(e.total_tokens_consumed for e in entries),
            benchmarks_included=sorted(all_benchmarks),
        )

        # Save locally
        await self._save_leaderboard(leaderboard)

        return leaderboard

    def _entries_from_results(
        self, results: dict[str, dict[str, BenchmarkResult]]
    ) -> list[LeaderboardEntry]:
        """Create leaderboard entries from direct results."""
        entries: list[LeaderboardEntry] = []

        for model_id, benchmark_results in results.items():
            benchmark_scores: dict[str, float] = {}
            total_tokens = 0

            for benchmark_name, result in benchmark_results.items():
                benchmark_scores[benchmark_name] = result.accuracy
                total_tokens += result.total_tokens

            # Overall score is the mean across benchmarks
            overall_score = (
                sum(benchmark_scores.values()) / len(benchmark_scores)
                if benchmark_scores
                else 0.0
            )

            # Get display name from model config
            model_name = model_id.replace("nous-", "").replace("-", " ").title()

            entries.append(
                LeaderboardEntry(
                    model_id=model_id,
                    model_name=model_name,
                    overall_score=overall_score,
                    benchmark_scores=benchmark_scores,
                    total_tokens_consumed=total_tokens,
                    last_evaluated=time.strftime("%Y-%m-%d", time.gmtime()),
                    num_evaluations=len(benchmark_results),
                )
            )

        return entries

    async def _entries_from_metrics(self, days: int) -> list[LeaderboardEntry]:
        """Create leaderboard entries from metrics database."""
        comparison = await self.metrics.get_model_comparison(days=days)
        entries: list[LeaderboardEntry] = []

        for model_id, benchmarks in comparison.items():
            benchmark_scores: dict[str, float] = {}
            total_tokens = 0
            total_runs = 0

            for bench_data in benchmarks:
                benchmark_scores[bench_data["benchmark"]] = bench_data["accuracy"]
                total_tokens += bench_data["total_tokens"]
                total_runs += bench_data["num_runs"]

            overall_score = (
                sum(benchmark_scores.values()) / len(benchmark_scores)
                if benchmark_scores
                else 0.0
            )

            model_name = model_id.replace("nous-", "").replace("-", " ").title()

            entries.append(
                LeaderboardEntry(
                    model_id=model_id,
                    model_name=model_name,
                    overall_score=overall_score,
                    benchmark_scores=benchmark_scores,
                    total_tokens_consumed=total_tokens,
                    last_evaluated=time.strftime("%Y-%m-%d", time.gmtime()),
                    num_evaluations=total_runs,
                )
            )

        return entries

    async def _save_leaderboard(self, leaderboard: Leaderboard) -> None:
        """Save leaderboard to local files."""
        # Save as JSON
        json_path = self._results_dir / "leaderboard.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self._leaderboard_to_dict(leaderboard), f, indent=2)

        # Save as CSV for easy viewing
        csv_path = self._results_dir / "leaderboard.csv"
        rows = []
        for entry in leaderboard.entries:
            row = {
                "rank": leaderboard.entries.index(entry) + 1,
                "model": entry.model_name,
                "model_id": entry.model_id,
                "overall_score": round(entry.overall_score, 4),
                **{f"score_{k}": round(v, 4) for k, v in entry.benchmark_scores.items()},
                "total_tokens": entry.total_tokens_consumed,
                "last_evaluated": entry.last_evaluated,
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False)

        logger.info(f"Leaderboard saved to {json_path} and {csv_path}")

    async def publish_to_huggingface(
        self, leaderboard: Leaderboard | None = None
    ) -> str:
        """Publish leaderboard results to HuggingFace datasets.

        Returns:
            URL of the published dataset.
        """
        if not self.settings.hf_token:
            logger.warning("No HuggingFace token configured, skipping publish")
            return ""

        if leaderboard is None:
            leaderboard = await self.generate_leaderboard()

        api = HfApi(token=self.settings.hf_token)
        repo_id = self.settings.hf_repo_id

        # Ensure repo exists
        try:
            create_repo(
                repo_id=repo_id,
                repo_type="dataset",
                token=self.settings.hf_token,
                exist_ok=True,
            )
        except Exception as e:
            logger.warning(f"Could not create/verify repo: {e}")

        # Upload leaderboard JSON
        leaderboard_data = json.dumps(
            self._leaderboard_to_dict(leaderboard), indent=2
        )

        api.upload_file(
            path_or_fileobj=leaderboard_data.encode("utf-8"),
            path_in_repo="leaderboard.json",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Update leaderboard — {leaderboard.last_updated}",
        )

        # Upload detailed results
        results_path = self._results_dir / "leaderboard.csv"
        if results_path.exists():
            api.upload_file(
                path_or_fileobj=str(results_path),
                path_in_repo="results/latest.csv",
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Update results CSV — {leaderboard.last_updated}",
            )

        # Upload historical snapshot
        snapshot_name = time.strftime("%Y-%m-%d", time.gmtime())
        api.upload_file(
            path_or_fileobj=leaderboard_data.encode("utf-8"),
            path_in_repo=f"history/{snapshot_name}.json",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Daily snapshot — {snapshot_name}",
        )

        url = f"https://huggingface.co/datasets/{repo_id}"
        logger.info(f"Published leaderboard to {url}")
        return url

    def _leaderboard_to_dict(self, leaderboard: Leaderboard) -> dict[str, Any]:
        """Convert leaderboard to serializable dict."""
        return {
            "last_updated": leaderboard.last_updated,
            "total_evaluations": leaderboard.total_evaluations,
            "total_tokens_consumed": leaderboard.total_tokens,
            "benchmarks": leaderboard.benchmarks_included,
            "entries": [
                {
                    "rank": i + 1,
                    "model_id": e.model_id,
                    "model_name": e.model_name,
                    "overall_score": round(e.overall_score, 4),
                    "benchmark_scores": {
                        k: round(v, 4) for k, v in e.benchmark_scores.items()
                    },
                    "total_tokens_consumed": e.total_tokens_consumed,
                    "last_evaluated": e.last_evaluated,
                    "num_evaluations": e.num_evaluations,
                }
                for i, e in enumerate(leaderboard.entries)
            ],
        }

    async def generate_markdown_report(
        self, leaderboard: Leaderboard | None = None
    ) -> str:
        """Generate a markdown report of the leaderboard."""
        if leaderboard is None:
            leaderboard = await self.generate_leaderboard()

        lines = [
            "# HermesEval Leaderboard",
            "",
            f"*Last updated: {leaderboard.last_updated}*",
            f"*Total evaluations: {leaderboard.total_evaluations:,}*",
            f"*Total tokens consumed: {leaderboard.total_tokens:,}*",
            "",
            "## Rankings",
            "",
            "| Rank | Model | Overall | " + " | ".join(leaderboard.benchmarks_included) + " |",
            "|------|-------|---------|" + "|".join(["------"] * len(leaderboard.benchmarks_included)) + "|",
        ]

        for i, entry in enumerate(leaderboard.entries):
            scores = " | ".join(
                f"{entry.benchmark_scores.get(b, 0.0):.3f}"
                for b in leaderboard.benchmarks_included
            )
            lines.append(
                f"| {i + 1} | {entry.model_name} | {entry.overall_score:.3f} | {scores} |"
            )

        lines.extend(["", "---", f"*Generated by HermesEval v0.1.0*"])

        report = "\n".join(lines)

        # Save report
        report_path = self._results_dir / "LEADERBOARD.md"
        report_path.write_text(report, encoding="utf-8")

        return report
