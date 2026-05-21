"""Configuration management for HermesEval using Pydantic settings."""

from __future__ import annotations

import logging
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


class TokenBudget(BaseSettings):
    """Token budget configuration for cost control."""

    daily_limit: int = Field(default=1_000_000, description="Max tokens per day")
    weekly_limit: int = Field(default=5_000_000, description="Max tokens per week")
    monthly_limit: int = Field(default=20_000_000, description="Max tokens per month")
    alert_threshold: float = Field(
        default=0.8, description="Alert when usage exceeds this fraction of limit"
    )
    cost_per_1k_input: float = Field(default=0.001, description="Cost per 1k input tokens")
    cost_per_1k_output: float = Field(default=0.002, description="Cost per 1k output tokens")

    model_config = {"env_prefix": "HERMESEVAL_BUDGET_"}


class EvalConfig(BaseSettings):
    """Evaluation-specific configuration."""

    max_concurrent_evals: int = Field(default=10, description="Max parallel eval tasks")
    timeout_seconds: float = Field(default=120.0, description="Timeout per eval call")
    max_retries: int = Field(default=3, description="Max retries on transient failures")
    retry_base_delay: float = Field(default=1.0, description="Base delay for exponential backoff")
    judge_model: str = Field(
        default="NousResearch/Hermes-3-Llama-3.1-70B",
        description="Model used for judging outputs",
    )
    judge_temperature: float = Field(default=0.0, description="Temperature for judge model")
    benchmark_dir: str = Field(default="./benchmarks", description="Directory for benchmark data")
    results_dir: str = Field(default="./results", description="Directory for eval results")

    model_config = {"env_prefix": "HERMESEVAL_EVAL_"}


class HuggingFaceConfig(BaseSettings):
    """HuggingFace integration configuration."""

    token: Optional[str] = Field(default=None, description="HuggingFace API token")
    dataset_org: str = Field(default="NousResearch", description="HF org for datasets")
    leaderboard_repo: str = Field(
        default="NousResearch/hermes-eval-leaderboard",
        description="HF repo for leaderboard dataset",
    )
    synthetic_repo: str = Field(
        default="NousResearch/hermes-eval-synthetic",
        description="HF repo for synthetic training data",
    )

    model_config = {"env_prefix": "HERMESEVAL_HF_"}


class GitHubConfig(BaseSettings):
    """GitHub integration configuration for community benchmarks."""

    token: Optional[str] = Field(default=None, description="GitHub API token")
    repo_owner: str = Field(default="NousResearch", description="GitHub repo owner")
    repo_name: str = Field(default="hermes-evals", description="GitHub repo name")
    benchmark_label: str = Field(
        default="benchmark-submission", description="Label for benchmark issues"
    )

    model_config = {"env_prefix": "HERMESEVAL_GITHUB_"}


class Settings(BaseSettings):
    """Main application settings for HermesEval."""

    # API Configuration
    api_key: str = Field(description="Nous Research API key")
    base_url: str = Field(
        default="https://api.nousresearch.com/v1",
        description="Nous Research API base URL",
    )

    # Models to evaluate
    models: list[str] = Field(
        default=[
            "NousResearch/Hermes-3-Llama-3.1-8B",
            "NousResearch/Hermes-3-Llama-3.1-70B",
            "NousResearch/Hermes-3-Llama-3.1-405B",
        ],
        description="List of model identifiers to evaluate",
    )

    # Sub-configurations
    token_budget: TokenBudget = Field(default_factory=TokenBudget)
    eval_config: EvalConfig = Field(default_factory=EvalConfig)
    huggingface: HuggingFaceConfig = Field(default_factory=HuggingFaceConfig)
    github: GitHubConfig = Field(default_factory=GitHubConfig)

    # Logging
    log_level: str = Field(default="INFO", description="Logging level")

    model_config = {"env_prefix": "HERMESEVAL_", "env_nested_delimiter": "__"}

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid_levels:
            raise ValueError(f"Invalid log level: {v}. Must be one of {valid_levels}")
        return upper

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return v.rstrip("/")

    def configure_logging(self) -> None:
        """Configure logging based on settings."""
        logging.basicConfig(
            level=getattr(logging, self.log_level),
            format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        logger.info("HermesEval configured with %d models", len(self.models))
