# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Development Guidelines

This document contains critical information about working with this codebase. Follow these guidelines precisely.

## Core Development Rules

1. Package Management
   - ONLY use uv, NEVER pip
   - Installation: `uv add package`
   - Running tools: `uv run tool`
   - Upgrading: `uv add --dev package --upgrade-package package`
   - FORBIDDEN: `uv pip install`, `@latest` syntax

2. Code Quality
   - Type hints required for all code
   - Public APIs must have docstrings
   - Functions must be focused and small
   - Follow existing patterns exactly
   - Line length: 88 chars maximum

3. Testing Requirements
   - Framework: `uv run pytest`
   - Async testing: use anyio, not asyncio
   - Coverage: test edge cases and errors
   - New features require tests
   - Bug fixes require regression tests

4. Code Style
    - PEP 8 naming (snake_case for functions/variables)
    - Class names in PascalCase
    - Constants in UPPER_SNAKE_CASE
    - Document with docstrings
    - Use f-strings for formatting

- For commits fixing bugs or adding features based on user reports add:
  ```bash
  git commit --trailer "Reported-by:<name>"
  ```
  Where `<name>` is the name of the user.

- For commits related to a Github issue, add
  ```bash
  git commit --trailer "Github-Issue:#<number>"
  ```
- NEVER ever mention a `co-authored-by` or similar aspects. In particular, never
  mention the tool used to create the commit message or PR.

## Development Philosophy

- **Simplicity**: Write simple, straightforward code
- **Readability**: Make code easy to understand
- **Performance**: Consider performance without sacrificing readability
- **Maintainability**: Write code that's easy to update
- **Testability**: Ensure code is testable
- **Reusability**: Create reusable components and functions
- **Less Code = Less Debt**: Minimize code footprint

## Coding Best Practices

- **Early Returns**: Use to avoid nested conditions
- **Descriptive Names**: Use clear variable/function names (prefix handlers with "handle")
- **Constants Over Functions**: Use constants where possible
- **DRY Code**: Don't repeat yourself
- **Functional Style**: Prefer functional, immutable approaches when not verbose
- **Minimal Changes**: Only modify code related to the task at hand
- **Function Ordering**: Define composing functions before their components
- **TODO Comments**: Mark issues in existing code with "TODO:" prefix
- **Simplicity**: Prioritize simplicity and readability over clever solutions
- **Build Iteratively** Start with minimal functionality and verify it works before adding complexity
- **Run Tests**: Test your code frequently with realistic inputs and validate outputs
- **Build Test Environments**: Create testing environments for components that are difficult to validate directly
- **Functional Code**: Use functional and stateless approaches where they improve clarity
- **Clean logic**: Keep core logic clean and push implementation details to the edges
- **File Organsiation**: Balance file organization with simplicity - use an appropriate number of files for the project scale


## Architecture Overview

lmms-eval is a comprehensive evaluation framework for Large Multimodal Models (LMMs) that supports text, image, video, and audio tasks. The codebase follows a modular architecture:

### Core Components

- `lmms_eval/__main__.py`: CLI entry point with argument parsing and evaluation orchestration
- `lmms_eval/evaluator.py`: Main evaluation logic and result aggregation
- `lmms_eval/api/`: Core API interfaces (model, task, metrics, filters, samplers)
- `lmms_eval/models/`: Model implementations organized by type:
  - `simple/`: Direct model implementations (70+ models including LLaVA, Qwen2-VL, etc.)
  - `chat/`: Chat-optimized model wrappers
  - `model_utils/`: Shared utilities for video loading, audio processing
- `lmms_eval/tasks/`: Task definitions (100+ benchmarks including MMMU, MME, VQA tasks)
- `lmms_eval/filters/`: Data processing filters (decontamination, extraction, selection)
- `lmms_eval/loggers/`: Result logging (W&B, evaluation tracking, HuggingFace Hub)
- `lmms_eval/llm_judge/`: LLM-as-a-judge infrastructure for subjective evaluations

### Key Design Patterns

- **Plugin Architecture**: Tasks and models are registered dynamically
- **Modular Evaluation**: Supports batched inference, caching, and distributed evaluation
- **Multi-Modal Processing**: Unified interface for text, image, video, and audio inputs
- **Extensible Metrics**: Custom evaluation metrics and LLM judges

## Common Commands

**Basic Evaluation:**
```bash
python -m lmms_eval --model qwen2_5_vl --model_args pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_pixels=12845056,attn_implementation=sdpa --tasks mmmu,mme --batch_size 128 --device cuda:0
```

**List Available Tasks:**
```bash
python -m lmms_eval --tasks list
```

**Run Single Test:**
```bash
python -m lmms_eval --model llava --model_args pretrained=liuhaotian/llava-v1.6-7b --tasks okvqa --limit 10
```

## Working with Models and Tasks

### Adding New Models
1. Models go in `lmms_eval/models/simple/` or `lmms_eval/models/chat/`
2. Follow existing patterns (see `qwen2_5_vl.py` as example)
3. Register model in `lmms_eval/models/__init__.py`
4. Key methods: `__init__`, `generate_until`, `loglikelihood` 

### Adding New Tasks
1. Create task directory in `lmms_eval/tasks/`
2. Include YAML config and `utils.py` with evaluation logic
3. Follow existing task patterns (see `mmmu/` as example)
4. Tasks auto-register via file discovery

### Model Arguments Format
```bash
--model_args "pretrained=model/path,device=cuda:0,dtype=float16,max_pixels=1024"
```

### Key Environment Variables
```bash
export HF_HOME="<cache_path>"      # HuggingFace cache
export HF_TOKEN="<token>"          # HuggingFace access token  
export OPENAI_API_KEY="<key>"      # For API-based models
export CUDA_VISIBLE_DEVICES="0,1"  # GPU selection
```


## Pull Requests

- Create a detailed message of what changed. Focus on the high level description of
  the problem it tries to solve, and how it is solved. Don't go into the specifics of the
  code unless it adds clarity.

- NEVER ever mention a `co-authored-by` or similar aspects. In particular, never
  mention the tool used to create the commit message or PR.

## Python Tools

## Code Formatting

1. Ruff
   - Format: `uv run ruff format .`
   - Check: `uv run ruff check .`
   - Fix: `uv run ruff check . --fix`
   - Critical issues:
     - Line length (88 chars)
     - Import sorting (I001)
     - Unused imports
   - Line wrapping:
     - Strings: use parentheses
     - Function calls: multi-line with proper indent
     - Imports: split into multiple lines

2. Code Formatting
   - Black: `uv run black --line-length=240 .` (matches pre-commit)
   - isort: `uv run isort --profile black .`
   - Pre-commit hooks: Black and isort run automatically on commit

3. Type Checking
   - Tool: `uv run pyright`
   - Requirements:
     - Explicit None checks for Optional
     - Type narrowing for strings
     - Version warnings can be ignored if checks pass

4. Pre-commit
   - Config: `.pre-commit-config.yaml`
   - Runs: on git commit
   - Tools: Black (line-length=240), isort (profile=black)
   - Manual run: `uv run pre-commit run --all-files`

## Error Resolution

1. CI Failures
   - Fix order:
     1. Formatting
     2. Type errors
     3. Linting
   - Type errors:
     - Get full line context
     - Check Optional types
     - Add type narrowing
     - Verify function signatures

2. Common Issues
   - Line length:
     - Break strings with parentheses
     - Multi-line function calls
     - Split imports
   - Types:
     - Add None checks
     - Narrow string types
     - Match existing patterns

3. Best Practices
   - Check git status before commits
   - Run formatters before type checks
   - Keep changes minimal
   - Follow existing patterns
   - Document public APIs
   - Test thoroughly