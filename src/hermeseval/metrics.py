"""Token usage tracking, cost estimation, and performance metrics."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiosqlite

from hermeseval.benchmarks import BenchmarkResult
from hermeseval.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class DailyMetrics:
    """Aggregated metrics for a single day."""

    date: str
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_requests: int = 0
    total_errors: int = 0
    benchmarks_run: int = 0
    models_evaluated: int = 0
    synthetic_samples_generated: int = 0
    mean_latency_ms: float = 0.0
    cost_estimate_usd: float = 0.0


@dataclass
class TokenBudgetStatus:
    """Current token budget status."""

    daily_budget: int
    daily_used: int
    daily_remaining: int
    monthly_projected: int
    yearly_projected: int
    utilization_pct: float
    on_track_for_target: bool
    target_yearly: int = 100_000_000_000_000  # 100T


class MetricsCollector:
    """Collects and stores evaluation metrics in SQLite.

    Tracks token usage, latency, accuracy, and cost across all evaluation runs.
    Provides projections and budget monitoring.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._db_path = self.settings.metrics_db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db: aiosqlite.Connection | None = None
        self._initialized = False

    async def _ensure_db(self) -> aiosqlite.Connection:
        """Ensure database connection and schema exist."""
        if self._db is None:
            self._db = await aiosqlite.connect(str(self._db_path))
            await self._create_schema()
            self._initialized = True
        return self._db

    async def _create_schema(self) -> None:
        """Create database schema if it doesn't exist."""
        db = self._db
        assert db is not None

        await db.executescript("""
            CREATE TABLE IF NOT EXISTS token_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                date TEXT NOT NULL,
                model_id TEXT NOT NULL,
                benchmark TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                request_count INTEGER NOT NULL DEFAULT 0,
                error_count INTEGER NOT NULL DEFAULT 0,
                mean_latency_ms REAL DEFAULT 0.0,
                component TEXT DEFAULT 'evaluation'
            );

            CREATE TABLE IF NOT EXISTS benchmark_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                date TEXT NOT NULL,
                model_id TEXT NOT NULL,
                benchmark TEXT NOT NULL,
                accuracy REAL NOT NULL,
                mean_score REAL NOT NULL,
                total_samples INTEGER NOT NULL,
                completed_samples INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                mean_latency_ms REAL DEFAULT 0.0,
                metadata TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS synthetic_generation (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                date TEXT NOT NULL,
                source_benchmark TEXT NOT NULL,
                source_model TEXT NOT NULL,
                failures_processed INTEGER NOT NULL DEFAULT 0,
                samples_generated INTEGER NOT NULL DEFAULT 0,
                tokens_used INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS daily_summary (
                date TEXT PRIMARY KEY,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_requests INTEGER NOT NULL DEFAULT 0,
                total_errors INTEGER NOT NULL DEFAULT 0,
                benchmarks_run INTEGER NOT NULL DEFAULT 0,
                models_evaluated INTEGER NOT NULL DEFAULT 0,
                synthetic_samples INTEGER NOT NULL DEFAULT 0,
                mean_latency_ms REAL DEFAULT 0.0,
                cost_estimate_usd REAL DEFAULT 0.0
            );

            CREATE INDEX IF NOT EXISTS idx_token_usage_date ON token_usage(date);
            CREATE INDEX IF NOT EXISTS idx_token_usage_model ON token_usage(model_id);
            CREATE INDEX IF NOT EXISTS idx_benchmark_results_date ON benchmark_results(date);
        """)
        await db.commit()

    async def record_benchmark_result(self, result: BenchmarkResult) -> None:
        """Record a benchmark evaluation result."""
        db = await self._ensure_db()
        now = time.time()
        date = time.strftime("%Y-%m-%d", time.gmtime(now))

        await db.execute(
            """INSERT INTO benchmark_results
               (timestamp, date, model_id, benchmark, accuracy, mean_score,
                total_samples, completed_samples, total_tokens, mean_latency_ms, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                now,
                date,
                result.model_id,
                result.benchmark_name,
                result.accuracy,
                result.mean_score,
                result.total_samples,
                result.completed_samples,
                result.total_tokens,
                result.mean_latency_ms,
                json.dumps(result.metadata),
            ),
        )

        # Also record token usage
        await db.execute(
            """INSERT INTO token_usage
               (timestamp, date, model_id, benchmark, total_tokens,
                request_count, mean_latency_ms, component)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                now,
                date,
                result.model_id,
                result.benchmark_name,
                result.total_tokens,
                result.completed_samples,
                result.mean_latency_ms,
                "evaluation",
            ),
        )

        await db.commit()

    async def record_synthetic_generation(
        self,
        benchmark: str,
        model: str,
        failures_processed: int,
        samples_generated: int,
        tokens_used: int,
    ) -> None:
        """Record synthetic data generation metrics."""
        db = await self._ensure_db()
        now = time.time()
        date = time.strftime("%Y-%m-%d", time.gmtime(now))

        await db.execute(
            """INSERT INTO synthetic_generation
               (timestamp, date, source_benchmark, source_model,
                failures_processed, samples_generated, tokens_used)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (now, date, benchmark, model, failures_processed, samples_generated, tokens_used),
        )

        # Record as token usage too
        await db.execute(
            """INSERT INTO token_usage
               (timestamp, date, model_id, benchmark, total_tokens,
                request_count, component)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (now, date, model, benchmark, tokens_used, failures_processed, "synthetic"),
        )

        await db.commit()

    async def get_daily_metrics(self, date: str | None = None) -> DailyMetrics:
        """Get aggregated metrics for a specific day."""
        db = await self._ensure_db()
        if date is None:
            date = time.strftime("%Y-%m-%d", time.gmtime())

        cursor = await db.execute(
            """SELECT
                COALESCE(SUM(total_tokens), 0),
                COALESCE(SUM(prompt_tokens), 0),
                COALESCE(SUM(completion_tokens), 0),
                COALESCE(SUM(request_count), 0),
                COALESCE(SUM(error_count), 0),
                COALESCE(AVG(mean_latency_ms), 0)
               FROM token_usage WHERE date = ?""",
            (date,),
        )
        row = await cursor.fetchone()

        cursor2 = await db.execute(
            """SELECT COUNT(DISTINCT benchmark), COUNT(DISTINCT model_id)
               FROM benchmark_results WHERE date = ?""",
            (date,),
        )
        row2 = await cursor2.fetchone()

        cursor3 = await db.execute(
            """SELECT COALESCE(SUM(samples_generated), 0)
               FROM synthetic_generation WHERE date = ?""",
            (date,),
        )
        row3 = await cursor3.fetchone()

        total_tokens = row[0] if row else 0
        cost_estimate = total_tokens * 0.5 / 1_000_000  # Rough estimate

        return DailyMetrics(
            date=date,
            total_tokens=row[0] if row else 0,
            prompt_tokens=row[1] if row else 0,
            completion_tokens=row[2] if row else 0,
            total_requests=row[3] if row else 0,
            total_errors=row[4] if row else 0,
            mean_latency_ms=row[5] if row else 0.0,
            benchmarks_run=row2[0] if row2 else 0,
            models_evaluated=row2[1] if row2 else 0,
            synthetic_samples_generated=row3[0] if row3 else 0,
            cost_estimate_usd=cost_estimate,
        )

    async def get_token_budget_status(self) -> TokenBudgetStatus:
        """Get current token budget utilization status."""
        today = time.strftime("%Y-%m-%d", time.gmtime())
        daily_metrics = await self.get_daily_metrics(today)

        daily_budget = self.settings.token_budget_daily
        daily_used = daily_metrics.total_tokens
        daily_remaining = max(0, daily_budget - daily_used)
        utilization_pct = daily_used / daily_budget if daily_budget > 0 else 0.0

        monthly_projected = daily_used * 30
        yearly_projected = daily_used * 365

        target_yearly = 100_000_000_000_000  # 100T
        on_track = yearly_projected >= target_yearly * 0.8  # Within 80% of target

        return TokenBudgetStatus(
            daily_budget=daily_budget,
            daily_used=daily_used,
            daily_remaining=daily_remaining,
            monthly_projected=monthly_projected,
            yearly_projected=yearly_projected,
            utilization_pct=utilization_pct,
            on_track_for_target=on_track,
            target_yearly=target_yearly,
        )

    async def get_model_comparison(
        self, benchmark: str | None = None, days: int = 30
    ) -> dict[str, Any]:
        """Get model comparison data for the leaderboard."""
        db = await self._ensure_db()

        query = """
            SELECT model_id, benchmark, AVG(accuracy) as avg_accuracy,
                   AVG(mean_score) as avg_score, SUM(total_tokens) as total_tokens,
                   COUNT(*) as num_runs
            FROM benchmark_results
            WHERE timestamp > ?
        """
        params: list[Any] = [time.time() - (days * 86400)]

        if benchmark:
            query += " AND benchmark = ?"
            params.append(benchmark)

        query += " GROUP BY model_id, benchmark ORDER BY avg_accuracy DESC"

        cursor = await db.execute(query, params)
        rows = await cursor.fetchall()

        results: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            model_id = row[0]
            if model_id not in results:
                results[model_id] = []
            results[model_id].append({
                "benchmark": row[1],
                "accuracy": row[2],
                "mean_score": row[3],
                "total_tokens": row[4],
                "num_runs": row[5],
            })

        return results

    async def close(self) -> None:
        """Close database connection."""
        if self._db:
            await self._db.close()
            self._db = None
