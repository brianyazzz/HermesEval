.PHONY: install test lint eval-daily eval-weekly publish-leaderboard clean help

PYTHON := python3
PIP := pip

help: ## Show this help message
	@echo "HermesEval - Automated Evaluation Framework"
	@echo ""
	@echo "Usage: make [target]"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install hermeseval and all dependencies
	$(PIP) install -e ".[dev]"
	pre-commit install

test: ## Run test suite with coverage
	pytest tests/ -v --cov=hermeseval --cov-report=term-missing --cov-report=html

lint: ## Run linting and type checking
	ruff check src/ tests/
	ruff format --check src/ tests/
	mypy src/hermeseval/

eval-daily: ## Run daily evaluation suite (all models, core benchmarks)
	hermeseval run \
		--models Hermes-3-Llama-3.1-8B,Hermes-3-Llama-3.1-70B,DeepHermes-3-Llama-3.1-8B \
		--benchmarks mmlu,hellaswag,arc_challenge,truthfulqa \
		--output results/daily/$(shell date +%Y-%m-%d).json \
		--verbose

eval-weekly: ## Run weekly evaluation suite (all models, extended benchmarks)
	hermeseval run \
		--models Hermes-3-Llama-3.1-8B,Hermes-3-Llama-3.1-70B,DeepHermes-3-Llama-3.1-8B \
		--benchmarks mmlu,hellaswag,arc_challenge,truthfulqa,gsm8k,humaneval,mt_bench \
		--output results/weekly/$(shell date +%Y-%m-%d).json \
		--verbose

publish-leaderboard: ## Generate and publish leaderboard to HuggingFace Hub
	hermeseval leaderboard \
		--results-dir results/ \
		--publish \
		--hub-repo NousResearch/hermes-eval-leaderboard

clean: ## Remove build artifacts and caches
	rm -rf build/ dist/ *.egg-info
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf htmlcov/ .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
