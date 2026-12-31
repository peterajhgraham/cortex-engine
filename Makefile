.PHONY: help install dev-install lint format typecheck test test-fast test-gpu \
        data checkpoints train-xs train-s train-m train-fsdp train-sliding eval eval-sliding \
        eval-per-bin eval-dense tune-transformer tune-gru eval-tuned-transformer \
        train-cortex train-rate-path eval-cortex eval-rate-path eval-second-session \
        eval-hand-paths eval-kalman \
        eval-lost-electrodes \
        bench-kernels bench-latency bench-serving bench-serving-http bench-quant verify-serving \
        figures demo demo-gif serve docker-build docker-build-cpu docker-up docker-up-cpu \
        docker-down clean

help:
	@echo "Cortex-Engine Makefile targets:"
	@echo ""
	@echo "  Setup:"
	@echo "    install        Editable install, model + serving dependencies only"
	@echo "    dev-install    Editable install + train/dev/figures extras, pinned by"
	@echo "                   constraints.txt (Python 3.12), + pre-commit hooks"
	@echo ""
	@echo "  Quality:"
	@echo "    lint           ruff, black --check, isort --check (what CI runs)"
	@echo "    format         Apply black + isort + ruff --fix"
	@echo "    typecheck      mypy --strict on cortex/"
	@echo "    test           Full test suite (GPU tests skip without CUDA)"
	@echo "    test-fast      Everything but GPU tests (what CI runs)"
	@echo "    test-gpu       GPU tests only (needs CUDA)"
	@echo ""
	@echo "  Data + training (DEVICE=cpu unless overridden):"
	@echo "    data           Download MC_Maze (DANDI 000128, ~690 MB) into ./data"
	@echo "    checkpoints    Fetch the trained checkpoints from git-lfs (395 MB)"
	@echo "    train-xs/-s/-m Train Cortex-XS / S / M, causal protocol"
	@echo "                   (TOKEN_BIN_MS=50 SEED=0 DEVICE=cpu; TAG=, OUT_DIR= rename/redirect output;"
	@echo "                   DEVICE=cuda trains in bf16 autocast, BF16= for fp32)"
	@echo "    eval           Trial-aligned eval: Wiener baselines + every trained Cortex checkpoint"
	@echo "    train-fsdp     Multi-GPU FSDP2 via torchrun (MODEL=s NPROC=2)"
	@echo "    train-cortex   Cortex, the model the README scores (SEED=0 DEVICE=cpu|mps|cuda);"
	@echo "                   first streams four earlier recordings (1.4 GB) and keeps 200 MB"
	@echo "    train-rate-path  The same network without the earlier days, FSDP loop, CPU (SEED=0)"
	@echo "    train-sliding  The same for the first version of Cortex, with attention (SEED=0)"
	@echo "    eval-sliding   Sliding-window eval: the 50 ms-stride checkpoints + Wiener/GRU/Transformer"
	@echo "    eval-per-bin   Per-bin eval (every 5 ms around onset) of the sliding models + onset"
	@echo "                   comparison with the trial-aligned ones, 10 threads"
	@echo "    eval-dense     eval-per-bin plus the 5 ms train-stride Cortex row and its intervals"
	@echo "    tune-transformer  Holdout sweep of the Transformer baseline (18 settings, about"
	@echo "                   20 CPU hours; JOBS=8 single-thread fits at a time)"
	@echo "    tune-gru       The same for the GRU baseline (17 settings, about 4 CPU hours)"
	@echo "    eval-tuned-transformer  eval-dense plus the tuned Transformer row"
	@echo "    eval-cortex    Every row of the README table, from the committed checkpoints"
	@echo "    eval-rate-path  eval-tuned-transformer plus the train-rate-path checkpoints"
	@echo "    eval-second-session  Train every sliding recipe on MC_Maze_Large (149 MB) and score it"
	@echo "    eval-hand-paths  Decoded against real hand paths on val: the data of the README picture"
	@echo "    eval-kalman    Choose a Kalman filter on the holdout, then score it on val"
	@echo "    eval-lost-electrodes  Every trained decoder with 0 to 50% of the electrodes silent"
	@echo ""
	@echo "  Benchmarks:"
	@echo "    bench-kernels  Triton kernel sweeps (CUDA) + regenerate results.md"
	@echo "                   (KERNELS_DIR=benchmarks/kernels/l4 keeps the committed A10 results)"
	@echo "    bench-latency  Live-paced sessions: p99 against 10 ms, and how many people fit (CKPT=path;"
	@echo "                   GRU=1 times the GRU baseline behind the same server)"
	@echo "    bench-serving  Maximum throughput, Cortex-S random weights: naive vs scheduler"
	@echo "    bench-serving-http  k6 against a running server (CORTEX_BASE=http://localhost:8080)"
	@echo "    bench-quant    INT8 R² on a trained checkpoint, one report per checkpoint (CKPT=path)"
	@echo "    verify-serving Serving R² on MC_Maze val matches the offline eval (CKPT=path)"
	@echo "    figures        Render the README figures (from the eval JSONs) and flowcharts"
	@echo ""
	@echo "  Serving:"
	@echo "    demo           Start server, send REST + WebSocket requests, stop"
	@echo "    demo-gif       Record make demo (trained XS weights) to docs/figures/demo.gif"
	@echo "    serve          Run the inference server locally (auto-reload)"
	@echo "    docker-build   Build the CUDA serving image (cortex-engine:latest)"
	@echo "    docker-build-cpu  Build the CPU serving image (cortex-engine:cpu)"
	@echo "    docker-up      Build and start the stack (engine + Prometheus + Grafana)"
	@echo "    docker-up-cpu  Same with the CPU image (no NVIDIA GPU needed)"
	@echo "    docker-down    Tear down the stack"
	@echo ""
	@echo "    clean          Remove caches and build artefacts"

# Ops without an MPS kernel run on CPU instead of raising (DEVICE=mps, or `auto`
# on a Mac). torch reads this only at import, so it is set for every target.
export PYTORCH_ENABLE_MPS_FALLBACK ?= 1

install:
	pip install -e .

# constraints.txt pins the stack behind the committed CPU results; its numpy has
# no Python 3.11 wheel, so this needs Python 3.12.
dev-install:
	pip install -c constraints.txt -e ".[dev,train,figures]"
	pre-commit install

LINT_PATHS := cortex tests scripts

lint:
	ruff check $(LINT_PATHS)
	black --check $(LINT_PATHS)
	isort --check-only $(LINT_PATHS)

format:
	black $(LINT_PATHS)
	isort $(LINT_PATHS)
	ruff check --fix $(LINT_PATHS)

typecheck:
	mypy cortex

test:
	pytest tests -v

test-fast:
	pytest tests -v -m "not gpu"

test-gpu:
	pytest tests -v -m gpu

data:
	python -c "from cortex.data.nlb import download_mc_maze; download_mc_maze('data')"

# Clones skip LFS files (.lfsconfig fetchexclude); this fetches them.
checkpoints:
	git lfs pull --exclude=""

# Selected recipe (benchmarks/training/experiments): 50 ms tokens, holdout selection.
# WANDB=1 also logs the run to Weights & Biases (after `wandb login`); off by default.
TOKEN_BIN_MS ?= 50
SEED ?= 0
# The committed results are CPU runs, and `--device auto` would pick MPS on a Mac.
# GPU runs opt in: make train-m DEVICE=cuda.
DEVICE ?= cpu
# bf16 autocast on CUDA by default (fp32 weights and optimizer; the train JSON
# records "precision"); BF16= opts out. CPU and MPS always train in fp32.
BF16 ?= $(if $(filter cuda%,$(DEVICE)),1)
# TAG overrides the output-name tag; OUT_DIR keeps a rerun from overwriting the
# committed files (both used by .github/workflows/repro.yml).
OUT_DIR ?= benchmarks/training
# Cortex-XS: e20, the XS preset cut to 32 latents and 2 layers (2.44 M params),
# one readout per velocity dim, 1,000 steps. ~2 min on a 4-core CPU.
train-xs:
	python scripts/train_benchmark.py --model xs --num-latents 32 --num-layers 2 \
	    --per-dim-readout --max-steps 1000 --warmup-steps 100 --eval-every 250 --device $(DEVICE) \
	    --token-bin-ms $(TOKEN_BIN_MS) --seed $(SEED) --tag $(or $(TAG),l32l2_tok$(TOKEN_BIN_MS)_seed$(SEED)) \
	    --out-dir $(OUT_DIR) $(if $(WANDB),--wandb) $(if $(BF16),--bf16)

train-s train-m: train-%:
	python scripts/train_benchmark.py --model $* --max-steps 2000 --device $(DEVICE) \
	    --token-bin-ms $(TOKEN_BIN_MS) --seed $(SEED) --tag $(or $(TAG),tok$(TOKEN_BIN_MS)_seed$(SEED)) \
	    --out-dir $(OUT_DIR) $(if $(WANDB),--wandb) $(if $(BF16),--bf16)

# Multi-GPU FSDP2 via torchrun (Hydra config; sliding-window data):
#   make train-fsdp MODEL=s NPROC=2 [ARGS="runtime.wandb_enabled=true"]
MODEL ?= s
NPROC ?= 1
train-fsdp:
	torchrun --nproc_per_node=$(NPROC) -m cortex.training.train --config-name=cortex_$(MODEL) $(ARGS)

# Sliding-window protocol (benchmarks/training/sliding_window.md): the e20
# architecture through the FSDP loop on CPU: batch 128, lr 1e-4, 12,000 steps,
# step chosen on the holdout, train windows every 5 ms (~1.8 passes over 10x
# phase-shifted windows; holdout and val keep the 50 ms stride). The 50 ms
# recipe was picked on the seed-0 holdout ("Closing the gap with the GRU"), the
# 5 ms train stride on all three holdouts ("Dense training", both in
# benchmarks/training/experiments/README.md). Val is left to the eval scripts
# (score_val=false). The committed 50 ms-stride checkpoints
# (cortex_xs_l32l2_tok50_sliding_seed*) stay in SLIDING_DIR for the reports below.
SLIDING_DIR := benchmarks/training/sliding
SLIDING_RUN := cortex_xs_l32l2_tok50_stride5_sliding_seed$(SEED)
train-sliding:
	python -m cortex.training.train --config-name=cortex_xs seed=$(SEED) \
	    experiment_name=$(SLIDING_RUN) \
	    model.num_latents=32 model.num_layers=2 model.per_dim_readout=true data.token_bin_ms=50 \
	    data.train_stride_ms=5 data.batch_size=128 training.lr=1e-4 \
	    training.max_steps=12000 training.warmup_steps=100 training.eval_every=500 \
	    training.score_val=false training.checkpoint_every=0 training.masked_spike_loss_weight=0 \
	    runtime.device=cpu runtime.mixed_precision=false runtime.checkpoint_dir=checkpoints/sliding
	cp checkpoints/sliding/$(SLIDING_RUN)/selected.pt $(SLIDING_DIR)/$(SLIDING_RUN)_final.pt
	cp checkpoints/sliding/$(SLIDING_RUN)/train.json $(SLIDING_DIR)/$(SLIDING_RUN)_train.json

# The checkpoints each report scores: SLIDING_CKPTS (50 ms train stride) are the
# Cortex row of sliding_window.md and per_bin.md; DENSE_CKPTS (make train-sliding)
# are the extra row of dense_training_val.md.
SLIDING_CKPTS := $(foreach s,0 1 2,$(SLIDING_DIR)/cortex_xs_l32l2_tok50_sliding_seed$(s)_final.pt)
DENSE_CKPTS := $(foreach s,0 1 2,$(SLIDING_DIR)/cortex_xs_l32l2_tok50_stride5_sliding_seed$(s)_final.pt)

# Scores the sliding-window checkpoints and trains the Wiener / GRU / Transformer rows.
eval-sliding:
	python scripts/eval_sliding_window.py $(foreach f,$(SLIDING_CKPTS),--checkpoint $(f))

# Per-bin protocol (benchmarks/training/per_bin.md): the sliding models at every 5 ms
# bin of [onset - 250, onset + 450) ms, and at onset next to the trial-aligned e20
# checkpoints. 10 threads, the setting of sliding_window.json: the script stops
# unless its sliding rows reproduce that report exactly.
E20_CKPTS := $(foreach s,0 1 2,benchmarks/training/cortex_xs_l32l2_tok50_seed$(s)_final.pt)
eval-per-bin:
	OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 python scripts/eval_per_bin.py --threads 10 \
	    $(foreach f,$(SLIDING_CKPTS),--checkpoint $(f)) \
	    $(foreach f,$(E20_CKPTS),--e20-checkpoint $(f))

# Dense training (benchmarks/training/dense_training.md): eval-per-bin plus the
# 5 ms train-stride Cortex as an extra row, both protocols, with its paired
# intervals against the committed Cortex row (which must still reproduce).
eval-dense:
	OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 python scripts/eval_per_bin.py --threads 10 \
	    $(foreach f,$(SLIDING_CKPTS),--checkpoint $(f)) \
	    $(foreach f,$(DENSE_CKPTS),--extra-checkpoint $(f)) \
	    $(foreach f,$(E20_CKPTS),--e20-checkpoint $(f)) \
	    --out benchmarks/training/dense_training_val.md

# Tuned baselines (benchmarks/training/experiments/README.md, "Tuning the
# Transformer" and "Tuning the GRU"). A sweep reads the holdout only: the committed
# recipe (T0 or G0) at the 10 threads of sliding_window.json, which it must
# reproduce, then every arm at one thread. It resumes: finished fits in
# checkpoints/tune_<baseline> are skipped. The export is the checkpoints behind the
# baseline's row: the tuned Transformer, which passed its rule, and the first GRU recipe.
JOBS ?= 8
tune-transformer: BASE := T0
tune-gru: BASE := G0
tune-transformer tune-gru: tune-%:
	for s in 0 1 2; do OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 \
	    python scripts/tune_baseline.py $* fit $(BASE) --seed $$s --threads 10 || exit 1; done
	for s in 1 2 3; do python scripts/tune_baseline.py $* stage $$s --jobs $(JOBS) || exit 1; done
	python scripts/tune_baseline.py $* report
	python scripts/tune_baseline.py $* export

TUNED_TRANSFORMER_CKPTS := $(foreach s,0 1 2,$(SLIDING_DIR)/transformer_tuned_sliding_seed$(s)_final.pt)
eval-tuned-transformer:
	OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 python scripts/eval_per_bin.py --threads 10 \
	    $(foreach f,$(SLIDING_CKPTS),--checkpoint $(f)) \
	    $(foreach f,$(DENSE_CKPTS),--extra-checkpoint $(f)) \
	    $(foreach f,$(TUNED_TRANSFORMER_CKPTS),--transformer-checkpoint $(f)) \
	    $(foreach f,$(E20_CKPTS),--e20-checkpoint $(f)) \
	    --out benchmarks/training/tuned_transformer_val.md

# Cortex (benchmarks/training/experiments/README.md, "Beating a GRU of Cortex's size", where
# it is C3): the network of train-rate-path, trained on four earlier days first, with 30% of
# the neurons hidden from every window. One fit runs at a time, under 9 GB of GPU memory.
CORTEX_RUN = cortex_xs_gru3_units3_days_tok50_stride5_sliding_seed$(1)
train-cortex:
	python scripts/fetch_other_days.py
	python scripts/beat_gru.py fit cortex-units3-long-days --seed $(SEED) --device $(DEVICE)
	python scripts/eval_beat_gru.py export --seed $(SEED) --device $(DEVICE)

eval-cortex:
	python scripts/eval_cortex.py scores

# The network without that training ("A rate path for Cortex", where it is C2): one latent
# per 50 ms bin, the sum of the bin's spikes, then three blocks whose
# time mixing is a GRU, with a target at every bin. 3 threads, the setting of the
# committed checkpoints.
RATE_PATH_RUN = cortex_xs_gru3_dense_lr3_drop1_tok50_stride5_sliding_seed$(1)
train-rate-path:
	OMP_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 python -m cortex.training.train \
	    --config-name=cortex_xs seed=$(SEED) experiment_name=$(call RATE_PATH_RUN,$(SEED)) \
	    model.rate_path=only model.max_time_bins=12 model.causal=true model.last_step_readout=true \
	    model.num_layers=3 model.recurrent_layers=3 model.dropout=0.1 \
	    data.token_bin_ms=50 data.train_stride_ms=5 data.train_step_targets=true data.batch_size=128 \
	    training.lr=3e-4 training.max_steps=12000 training.warmup_steps=100 training.eval_every=500 \
	    training.score_val=false training.checkpoint_every=0 training.masked_spike_loss_weight=0 \
	    runtime.device=cpu runtime.mixed_precision=false runtime.checkpoint_dir=checkpoints/sliding
	cp checkpoints/sliding/$(call RATE_PATH_RUN,$(SEED))/selected.pt $(SLIDING_DIR)/$(call RATE_PATH_RUN,$(SEED))_final.pt
	cp checkpoints/sliding/$(call RATE_PATH_RUN,$(SEED))/train.json $(SLIDING_DIR)/$(call RATE_PATH_RUN,$(SEED))_train.json

RATE_PATH_CKPTS := $(foreach s,0 1 2,$(SLIDING_DIR)/$(call RATE_PATH_RUN,$(s))_final.pt)
eval-rate-path:
	OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 python scripts/eval_per_bin.py --threads 10 \
	    $(foreach f,$(SLIDING_CKPTS),--checkpoint $(f)) \
	    $(foreach f,$(DENSE_CKPTS),--extra-checkpoint $(f)) \
	    --cortex-row "Cortex, rate path" $(RATE_PATH_CKPTS) \
	    $(foreach f,$(TUNED_TRANSFORMER_CKPTS),--transformer-checkpoint $(f)) \
	    $(foreach f,$(E20_CKPTS),--e20-checkpoint $(f)) \
	    --out benchmarks/training/rate_path_val.md

# Every sliding recipe, frozen, from scratch on another day's recording (DANDI 000138).
eval-second-session:
	for m in C1 C2 GRU GRU-long T1; do for s in 0 1 2; do OMP_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 \
	    python scripts/eval_second_session.py fit $$m --seed $$s || exit 1; done; done
	python scripts/eval_second_session.py score

# Needs `make data checkpoints`. `make figures` draws the result.
eval-hand-paths:
	python scripts/eval_hand_paths.py

eval-kalman:
	python scripts/eval_kalman.py screen
	python scripts/eval_kalman.py score

# The first report (scripts/eval_lost_electrodes.py) has more decoders and an older Cortex.
eval-lost-electrodes:
	python scripts/eval_cortex.py electrodes

# Causal protocol; scores every trained checkpoint and keeps the GRU/Transformer
# rows already in the report (add --neural-baselines to retrain them).
eval:
	python scripts/eval_trial_aligned.py --keep-neural-baselines --device $(DEVICE) \
	    $(foreach f,$(wildcard benchmarks/training/cortex_*_final.pt),--checkpoint $(f))

# The committed results in benchmarks/kernels are from an A10; another card gets its own
# KERNELS_DIR, so they are not overwritten.
KERNELS_DIR ?= benchmarks/kernels
bench-kernels:
	python -m cortex.kernels.bench_tokenizer --output $(KERNELS_DIR)/tokenizer.json
	python -m cortex.kernels.bench_sparse_xattn --output $(KERNELS_DIR)/sparse_xattn.json
	python -m cortex.kernels.bench_fused_rmsnorm --output $(KERNELS_DIR)/fused_rmsnorm.json
	python scripts/render_kernel_results.py $(KERNELS_DIR)

# The checkpoint the README's accuracy numbers come from (seed 0 of make train-cortex).
SHIPPED := $(SLIDING_DIR)/$(call CORTEX_RUN,0)_final.pt

# Needs `make data checkpoints`. CORTEX_* variables reach the server.
bench-latency:
	python scripts/latency_test.py $(if $(GRU),--gru) --streams 1 --find-capacity \
	    --checkpoint $(or $(CKPT),$(if $(GRU),$(SLIDING_DIR)/gru_sliding_seed0_final.pt,$(SHIPPED))) \
	    --output benchmarks/serving/latest_latency.md

bench-serving:
	python scripts/load_test.py --compare --model s --concurrency 8 --requests 500 \
	    --output benchmarks/serving/latest.md

CORTEX_BASE ?= http://localhost:8080
bench-serving-http:
	k6 run -e CORTEX_BASE=$(CORTEX_BASE) ops/k6/load_test.js

# One report per checkpoint (cortex_xs_..._seed0_final.pt -> results_xs_..._seed0.md),
# so the committed reports are never overwritten.
bench-quant:
	$(if $(CKPT),,$(error CKPT=path/to/checkpoint.pt is required))
	python scripts/eval_quantization.py --checkpoint $(CKPT) \
	    --out benchmarks/quantization/results_$(patsubst cortex_%_final,%,$(basename $(notdir $(CKPT)))).md

# Needs `make data checkpoints`. Exits 1 if the served R² differs from the offline one.
verify-serving:
	python scripts/verify_serving.py $(or $(CKPT),$(SHIPPED))

# Every point is read from the JSONs written by `make eval-cortex` and `make eval-hand-paths`.
figures:
	python scripts/render_hero_figure.py
	python scripts/render_hand_paths.py
	python scripts/render_diagrams.py

demo:
	python scripts/demo.py

# Needs asciinema + agg and `make checkpoints`.
demo-gif:
	scripts/record_demo.sh

serve:
	uvicorn cortex.serve.app:app --host 0.0.0.0 --port 8080 --reload

# Also tagged with the chart's appVersion, the tag the Helm chart deploys by default.
CHART_VERSION := $(shell sed -n 's/^appVersion: *"\(.*\)"/\1/p' ops/helm/cortex-engine/Chart.yaml)
docker-build:
	docker build -t cortex-engine:latest -t cortex-engine:$(CHART_VERSION) -f ops/docker/Dockerfile .

docker-build-cpu:
	docker build -t cortex-engine:cpu -f ops/docker/Dockerfile.cpu .

# --build: otherwise compose reuses a stale local image after code changes.
docker-up:
	docker compose -f ops/docker/docker-compose.yml up -d --build

docker-up-cpu:
	docker compose -f ops/docker/docker-compose.yml -f ops/docker/docker-compose.cpu.yml up -d --build

# --profile '*': also removes the profiled loadgen and otel-collector containers.
docker-down:
	docker compose -f ops/docker/docker-compose.yml --profile '*' down

# The last line drops package dirs of deleted modules left holding only
# __pycache__ (git does not track empty dirs).
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	rm -rf .hypothesis/ build/ dist/ *.egg-info/
	find cortex -type d -empty -delete
