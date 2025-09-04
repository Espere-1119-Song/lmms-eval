# Repository Guidelines

## Project Structure & Module Organization
- Source: `lmms_eval/` (entry `__main__.py`, core `evaluator.py`, `utils.py`). Submodules: `models/`, `tasks/`, `api/`, `loggers/`.
- Docs & Guides: `docs/` (commands, task/model guides), quick scripts in `examples/models/*.sh`.
- Utilities: `tools/`, analysis/visualization in `visualize/`, example configs in `miscs/`.
- Results: put artifacts in `results/` (JSON/JSONL, tables, plots).

## Architecture Overview
- CLI: `lmms_eval/__main__.py` parses args and orchestrates runs (`cli_evaluate`, `cli_evaluate_single`).
- Task registry: `lmms_eval/tasks/` plus `api/registry.py` map task names to implementations; `TaskManager` resolves wildcards and groups.
- Evaluator: `evaluator.simple_evaluate` builds requests, handles batching, caching, logging, and metric aggregation.
- Models: `lmms_eval/models/` adapters wrap HF, vLLM, OpenAI-compatible, etc.; pass via `--model` and `--model_args`.
- Logging: `loggers/` with `EvaluationTracker` and optional Weights & Biases (`--wandb_args`, `--log_samples`).
- Extend: add a task under `lmms_eval/tasks/<task_name>/` (see `docs/task_guide.md`) or a model under `lmms_eval/models/<model_name>.py`.

## Build, Test, and Development Commands
- Install (editable + extras): `pip install -e ".[metrics,audio]"` (Python ≥3.9). Optional: `pre-commit install`.
- Format/Lint: `black . --line-length 240` and `isort . --profile black` (or run `pre-commit run -a`).
- CLI help: `lmms-eval --help` or `python -m lmms_eval --help`.
- Quick smoke run: `python -m lmms_eval --model hf --model_args pretrained=liuhaotian/llava-v1.6-7b --tasks mme --limit 5`.
- Example scripts: `bash examples/models/qwen2vl.sh` (see more under `examples/models/`).

## Coding Style & Naming Conventions
- Python style: Black (line length 240), isort (profile black), 4‑space indent, type hints preferred.
- Naming: modules/functions `snake_case`, classes `PascalCase`, constants `UPPER_SNAKE_CASE`.
- Configs: YAML for eval configs; keep paths relative and portable.

## Testing Guidelines
- No formal unit test suite is enforced; validate with tiny subsets: `--limit 5` for smoke checks (do not use for final metrics; the CLI warns accordingly).
- Log outputs for inspection: use `--log_samples --output_path results/run_<date>/`.
- Repro via config: `python -m lmms_eval --config miscs/example_eval.yaml`.
- For model dry-runs and checks, see `examples/models/*.sh` and `docs/run_examples.md`.

## Commit & Pull Request Guidelines
- Commits: follow conventional prefixes when possible (e.g., `fix:`, `docs:`, `feat(models):`). Keep messages imperative and scoped.
- PRs must include: clear description (what/why), repro command(s), affected tasks/models, and sample results (attach under `results/` or paste a table). Link related issues.
- Update docs/examples when behavior or interfaces change (e.g., `docs/task_guide.md`, `examples/models/`). Ensure `pre-commit` passes.

## Security & Configuration Tips
- Never commit secrets. Provide API keys via env vars like `OPENAI_API_KEY`, `HF_TOKEN`, `REKA_API_KEY`. Optionally use `.env` (supported via `python-dotenv`).
- Recommended env setup: set `HF_HOME`, enable `HF_HUB_ENABLE_HF_TRANSFER=1`. Use `--trust_remote_code` only when sources are trusted.
