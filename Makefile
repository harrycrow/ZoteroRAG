.PHONY: help install test lint format clean run ui docker

help: ## Show this help message
	@echo "ZoteroRAG - Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install the package with development dependencies
	pip install -e ".[dev]"

test: ## Run tests
	pytest tests/ -v

lint: ## Run linting
	ruff check src/ tests/

format: ## Format code
	ruff format src/ tests/

clean: ## Clean up generated files
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf faiss_index.*

run: ## Run development server with API and UI
	uvicorn zoterorag.api.main:app --reload --host 0.0.0.0 --port 8000

ui: ## Run Gradio UI only
	python -c "from zoterorag.ui.gradio import launch_gradio_ui; launch_gradio_ui()"

docker: ## Start all services with docker-compose
	docker-compose up -d 