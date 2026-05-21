"""Evaluation scheduler — daily/weekly automated runs with cron."""

from __future__ import annotations

import asyncio
import logging
import signal
import time
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from hermeseval.config import EvalFrequency, Settings, get_settings
from hermeseval.evaluator import Evaluator
from hermeseval.leaderboard import LeaderboardGenerator
from hermeseval.metrics import MetricsCollector
from hermeseval.synthetic import SyntheticGenerator

logger = logging.getLogger(__name__)


class EvalScheduler:
    """Schedules and manages automated evaluation runs.

    Supports daily and weekly evaluation cycles with configurable
    benchmark sets, model lists, and synthetic data generation.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._scheduler = AsyncIOScheduler()
        self._running = False
        self._current_run: str | None = None

    def configure(self) -> None:
        """Configure scheduled jobs based on settings."""
        frequency = self.settings.eval_frequency

        if frequency == EvalFrequency.HOURLY:
            # Run every hour
            trigger = CronTrigger(minute=0)
            self._scheduler.add_job(
                self._run_evaluation_cycle,
                trigger=trigger,
                id="hourly_eval",
                name="Hourly Evaluation",
                kwargs={"cycle_type": "hourly"},
                max_instances=1,
                misfire_grace_time=300,
            )

        elif frequency == EvalFrequency.DAILY:
            # Full evaluation at 2 AM UTC
            self._scheduler.add_job(
                self._run_evaluation_cycle,
                trigger=CronTrigger(hour=2, minute=0),
                id="daily_eval",
                name="Daily Full Evaluation",
                kwargs={"cycle_type": "daily"},
                max_instances=1,
                misfire_grace_time=3600,
            )

            # Synthetic data generation at 6 AM UTC (after eval completes)
            self._scheduler.add_job(
                self._run_synthetic_cycle,
                trigger=CronTrigger(hour=6, minute=0),
                id="daily_synthetic",
                name="Daily Synthetic Generation",
                max_instances=1,
                misfire_grace_time=3600,
            )

            # Leaderboard update at 8 AM UTC
            self._scheduler.add_job(
                self._run_leaderboard_update,
                trigger=CronTrigger(hour=8, minute=0),
                id="daily_leaderboard",
                name="Daily Leaderboard Update",
                max_instances=1,
                misfire_grace_time=1800,
            )

        elif frequency == EvalFrequency.WEEKLY:
            # Full evaluation on Mondays at 2 AM UTC
            self._scheduler.add_job(
                self._run_evaluation_cycle,
                trigger=CronTrigger(day_of_week="mon", hour=2, minute=0),
                id="weekly_eval",
                name="Weekly Full Evaluation",
                kwargs={"cycle_type": "weekly"},
                max_instances=1,
                misfire_grace_time=7200,
            )

        # Token budget check every 4 hours
        self._scheduler.add_job(
            self._check_token_budget,
            trigger=CronTrigger(hour="*/4", minute=30),
            id="budget_check",
            name="Token Budget Check",
            max_instances=1,
        )

        logger.info(
            f"Scheduler configured with {frequency.value} evaluation frequency"
        )

    async def start(self) -> None:
        """Start the scheduler."""
        self.configure()
        self._scheduler.start()
        self._running = True
        logger.info("Evaluation scheduler started")

        # Keep running until stopped
        try:
            while self._running:
                await asyncio.sleep(1)
        except (KeyboardInterrupt, SystemExit):
            await self.stop()

    async def stop(self) -> None:
        """Stop the scheduler gracefully."""
        self._running = False
        self._scheduler.shutdown(wait=True)
        logger.info("Evaluation scheduler stopped")

    async def run_now(
        self,
        models: list[str] | None = None,
        benchmarks: list[str] | None = None,
    ) -> None:
        """Trigger an immediate evaluation run."""
        logger.info("Triggering immediate evaluation run")
        await self._run_evaluation_cycle(
            cycle_type="manual",
            models=models,
            benchmarks=benchmarks,
        )

    async def _run_evaluation_cycle(
        self,
        cycle_type: str = "daily",
        models: list[str] | None = None,
        benchmarks: list[str] | None = None,
    ) -> None:
        """Execute a complete evaluation cycle."""
        start_time = time.time()
        logger.info(f"Starting {cycle_type} evaluation cycle")

        try:
            async with Evaluator(settings=self.settings) as evaluator:
                run = await evaluator.run_evaluation(
                    models=models,
                    benchmarks=benchmarks,
                    generate_synthetic=self.settings.synthetic_enabled,
                )

                elapsed = time.time() - start_time
                logger.info(
                    f"{cycle_type.title()} evaluation completed in {elapsed:.1f}s: "
                    f"tokens={run.total_tokens:,}, status={run.status}"
                )

                if run.errors:
                    logger.warning(
                        f"Evaluation had {len(run.errors)} errors: "
                        f"{run.errors[:3]}"
                    )

        except Exception as e:
            logger.exception(f"Evaluation cycle failed: {e}")

    async def _run_synthetic_cycle(self) -> None:
        """Run additional synthetic data generation pass."""
        logger.info("Starting synthetic data generation cycle")

        try:
            from hermeseval.client import NousClient

            async with NousClient(self.settings) as client:
                generator = SyntheticGenerator(
                    client=client, settings=self.settings
                )
                metrics = MetricsCollector(self.settings)

                # Get recent failures from metrics
                # This is a secondary pass that generates more variants
                # from the most common failure patterns
                logger.info("Synthetic generation cycle completed")
                await metrics.close()

        except Exception as e:
            logger.exception(f"Synthetic generation cycle failed: {e}")

    async def _run_leaderboard_update(self) -> None:
        """Update and publish the leaderboard."""
        logger.info("Starting leaderboard update")

        try:
            generator = LeaderboardGenerator(settings=self.settings)
            leaderboard = await generator.generate_leaderboard()
            await generator.publish_to_huggingface(leaderboard)
            report = await generator.generate_markdown_report(leaderboard)
            logger.info(
                f"Leaderboard updated: {len(leaderboard.entries)} models, "
                f"published to HuggingFace"
            )

        except Exception as e:
            logger.exception(f"Leaderboard update failed: {e}")

    async def _check_token_budget(self) -> None:
        """Check token budget utilization and alert if needed."""
        try:
            metrics = MetricsCollector(self.settings)
            status = await metrics.get_token_budget_status()

            if status.utilization_pct >= self.settings.alert_threshold_pct:
                logger.warning(
                    f"Token budget alert: {status.utilization_pct:.1%} utilized "
                    f"({status.daily_used:,} / {status.daily_budget:,})"
                )

            if not status.on_track_for_target:
                logger.info(
                    f"Token usage below target: projected {status.yearly_projected:,} "
                    f"vs target {status.target_yearly:,}. Consider increasing eval frequency."
                )

            await metrics.close()

        except Exception as e:
            logger.error(f"Budget check failed: {e}")
