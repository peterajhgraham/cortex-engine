# Contributing

Start with [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) (what the project is,
its targets and the phase plan), then [`ROADMAP.md`](ROADMAP.md#status-at-a-glance)
(what is done, open and next) and [`BENCHMARKS.md`](BENCHMARKS.md) (every number
and whether it is measured, derived, pending or superseded).

## Core engineering principles

1. **Profile before optimizing.** Never write a Triton kernel for an op that takes less than 5% of inference time. Measure first, document the bottleneck, then optimize.
2. **Every claim has a benchmark.** "5x faster" without a reproducible benchmark is marketing. Every speedup gets a script in `benchmarks/` that anyone can run.
3. **Honest reporting.** When the optimized version is slower at certain input sizes, document that. When quantization drops accuracy, report it. Honest engineering is worth more than a polished demo.
   - **Tune baselines like the model.** Choose baseline hyperparameters (e.g. the ridge penalty) by cross-validation on the training split, and give them the same input information (spike timing) the model gets.
   - **Decode causally.** The input window must end at the target time; a closed-loop BCI cannot see the future. The acausal protocol exists only to compare against old results.
   - **Benchmark the production path against the production baseline.** Load tests go through the scheduler; kernels are compared with what the model actually runs (SDPA, cuBLAS), never only with an eager reference.
   - **Verify on real data.** A refactor of data, training or eval code must reproduce the committed results exactly on the MC_Maze file before it lands. Exact means bit for bit against a run of the old code with the same command on the same CPU and thread count: floating-point results differ between machines (see [the experiment log](benchmarks/training/experiments/README.md), "Same code, other CPUs").
4. **FSDP from day one.** Even on a single GPU. The infrastructure is the point.
5. **Type everything.** Strict mypy. Pydantic for I/O boundaries. The codebase should read like production code, not research code.
6. **Tests are not optional.** Every kernel has a correctness test against a PyTorch reference. Every API endpoint has integration tests. The training loop has smoke tests.

If a benchmark target is not met, document the actual numbers and explain why.
Honest reporting beats overclaiming every time.

## Tracking work and GPU runs

**[`ROADMAP.md`](ROADMAP.md#status-at-a-glance) "Status at a glance" is the single
tracker** for open work, in-flight PRs and the GPU to-do list. Any PR that opens,
merges or closes a PR updates it in that same PR. Numbers and their status live in
[`BENCHMARKS.md`](BENCHMARKS.md); do not copy them into other docs.

**GPU policy.** Anything that needs an NVIDIA GPU (serving latency, Triton kernels
and their tests, Cortex-M training, anything CUDA-only) is not run mid-task: it goes,
with its exact command, on the single L4 session list in
[`ROADMAP.md` item 1](ROADMAP.md#1-the-l4-session-numbers-that-need-a-gpu), which
states the rules, and CPU work carries on. CUDA-only code is implemented only when its
equivalence can be tested on CPU. Never estimate a GPU number, and record the hardware
for every number.

## File and directory conventions

- **Module organization:** each top-level concern is its own subpackage under `cortex/`. Imports between subpackages are unidirectional (training imports models, serve imports models, models imports nothing from the others).
- **Configs live in `configs/`** as Hydra YAML. No magic numbers in code: a hyperparameter goes in a config.
- **Tests mirror source structure.** `cortex/models/cortex.py` is tested by `tests/unit/test_models_cortex.py`.
- **Benchmarks live in `benchmarks/`**, one subdirectory per concern. Each benchmark produces a markdown report and, ideally, a JSON dump of the raw numbers for later comparison.
- **Documentation is in `docs/`.** Public-facing material in the README, deeper material in `docs/`.

## Coding standards

- Python 3.11+ (the pinned environment is 3.12).
- Strict typing: `mypy --strict` on the `cortex` package.
- Black formatting, ruff linting, isort imports (configured in `pyproject.toml`); the pre-commit hooks must pass before any commit.
- Every public function has a docstring, with shapes annotated for tensor inputs and outputs.
- einops for any tensor reshape that involves more than two dimensions.
- Logging: never `print` in `cortex/`; use structlog.
- Comments state invariants and reasons, not a narration of the change.

Dependencies are declared in `pyproject.toml`. Core (models and serving): torch
(on Linux the CUDA wheels bring triton), einops, numpy, pydantic, structlog. The
`train` extra: hydra-core, omegaconf, pynwb, dandi, wandb. Serving: fastapi,
uvicorn, prometheus-client, opentelemetry-api. Testing: pytest, pytest-asyncio,
hypothesis. Quality: mypy, ruff, black, pre-commit.

## What not to do

- Do not use `accelerate launch` as the training entry point. FSDP is implemented directly; the point is to show how it works.
- Do not use bitsandbytes one-liners for quantization. Calibration is implemented by hand.
- Do not use `print` for logging. Use structlog.
- Do not catch broad exceptions. Catch specific ones, with context.
- Do not write a Triton kernel before profiling proves the op is a bottleneck.
- Do not skip the baselines. A 5x speedup claim needs a 1x measurement on the same hardware.
- Do not use Flask, Django or any sync web framework. FastAPI, async only.
- Do not commit large files. Use git-lfs or W&B artifacts for checkpoints.
- Do not import torch in code that is meant to be torch-free (e.g. the schedulers' core logic).

## Workflow per change

1. Read the phase's deliverables and definition of done in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).
2. Write the tests first where possible, especially for kernels (correctness against the reference).
3. Implement.
4. Run the benchmarks and record the numbers in the relevant `benchmarks/` markdown.
5. Record what was completed in `ROADMAP.md` "Status at a glance" and, for new numbers, in `BENCHMARKS.md`. The README is written for readers new to neuroscience and machine learning: explain a term where it first appears, and keep technical detail in the fold-out sections.
6. Commit with a message that names the phase, e.g. `[phase-2] Triton fused tokenizer kernel`.

## Where to look when stuck

- Triton: the official Triton tutorials, and Liger Kernel for patterns.
- FSDP: the PyTorch FSDP tutorials. The FSDP2 API (torch >= 2.5) is preferred.
- Continuous batching: the vLLM scheduler source. Understand the concept, then implement it from scratch.
- NLB data: the nlb_tools repo on GitHub and Pei et al. 2021.
- Perceiver IO: Jaegle et al. 2021, then the DeepMind reference implementation.

## Dev environment, tests and submitting

**Dev environment:** Clone the repo, create and activate a virtual environment yourself (`make dev-install` installs into the active Python; it does not create one), then run `make dev-install`. It installs the package with the `dev`, `train` and `figures` extras, pinned by `constraints.txt` (the environment behind the committed CPU results), and installs the pre-commit hooks. The pins need Python 3.12: `python3.12 -m venv .venv && . .venv/bin/activate && make dev-install`. On a Linux machine without a GPU, use the CPU torch wheels instead: `pip install -c constraints.txt --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev,train,figures]" && pre-commit install`. Triton installs on Linux only; on other platforms the kernels fall back to PyTorch. Verify with `python -c "import cortex; print('ok')"`.

**Running tests:** `make test-fast` runs the CPU suite (`pytest -m "not gpu"`), as CI does. `make test-gpu` runs the tests marked `gpu` (the Triton kernels and a bf16 training step), which need a CUDA GPU.

**Submitting a change:** Open a PR against `main` with a commit message prefixed by the affected phase (e.g., `[phase-2] fix sparse xattn masking`). Before pushing, run what CI runs: `make lint typecheck test-fast`, plus `black --check cortex tests scripts` and `isort --check-only cortex tests scripts`; CI also lints the Helm chart (`helm lint --strict ops/helm/cortex-engine`). If your change touches a kernel or serving path, include a benchmark or latency comparison in the PR description — claims without numbers are rejected per the project's core engineering principle.
