# Contributing

## Branching
- `main` — deployable; protected, CD pipeline deploys from here.
- `develop` — integration branch for in-progress work.
- Feature branches: `feature/<short-description>`.

## Before opening a PR
1. `pytest tests/ --cov=core --cov=api` — tests pass, coverage doesn't regress.
2. `flake8 .` and `mypy core/ api/` — clean.
3. `bandit -r core/ api/` — no new high-severity findings.
4. If you touched a retrieval/prompt component, run a quick RAGAS check via
   `core/evaluation/rag_evaluator.py` against a few representative queries.

## Code style
- Type hints on public functions.
- Structured logging via `logger/log_manager.py` (`log_info`, `log_error`)
  instead of bare `print`.
- New config values go in `config/settings.yaml`, read through
  `utils/config_loader.get(...)` — don't read YAML/env directly in business
  logic modules.

## Adding a new document loader
Add the parser to `core/data_ingestion/`, register the extension in
`document_ingestion.supported_formats` in `config/settings.yaml`, and add a
test fixture + unit test in `tests/`.
