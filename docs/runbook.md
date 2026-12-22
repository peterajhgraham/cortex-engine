# Runbook

Operational procedures for Cortex-Engine.

---

## Deployment

### Local development

```bash
make dev-install
make serve  # http://localhost:8080
```

### Full stack with observability (CUDA host)

```bash
make docker-build
make docker-up
# API:        http://localhost:8080
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3000  (admin / admin)
# OTel:       localhost:4317 (gRPC)
```

### Full stack on a CPU-only machine (Mac / CI)

```bash
docker compose \
  -f ops/docker/docker-compose.yml \
  -f ops/docker/docker-compose.cpu.yml \
  up
```

This uses `Dockerfile.cpu` (Python 3.12-slim, CPU PyTorch) and removes the
NVIDIA GPU device reservation.

### Production deployment (Kubernetes)

The Helm chart lives in `ops/helm/cortex-engine/`. Validate before applying:

```bash
helm lint ops/helm/cortex-engine
helm install cortex ops/helm/cortex-engine \
  --namespace cortex \
  --create-namespace \
  --set config.otelEndpoint=http://otel-collector.observability:4317 \
  --set checkpoint.existingClaim=cortex-weights \
  --set checkpoint.file=cortex_s_tok50_seed0_final.pt
```

The checkpoint volume (a PVC via `checkpoint.existingClaim`, or `checkpoint.hostPath`)
is mounted read-only at `/checkpoints`, and the pod gets
`CORTEX_CHECKPOINT=/checkpoints/<file>`. Without `checkpoint.file` the engine serves
random weights; a configured checkpoint that does not exist fails startup.

Rolling update:

```bash
helm upgrade cortex ops/helm/cortex-engine \
  --set image.tag=<new-sha>
```

---

## Observability Stack

| Service | URL | Credentials |
|---|---|---|
| Inference API | http://localhost:8080 | — |
| Prometheus | http://localhost:9090 | — |
| Grafana | http://localhost:3000 | admin / admin |
| OTel collector | localhost:4317 (gRPC) | — |

### Grafana dashboards

Three dashboards are auto-provisioned at startup from `ops/dashboards/`:

| Dashboard | UID | What to look at |
|---|---|---|
| Traffic | `cortex-traffic` | Request rate, error rate, queue depth |
| Latency | `cortex-latency` | p50/p95/p99 end-to-end, SLO burn gauge |
| Resources | `cortex-resources` | Process CPU and memory (RSS), GPU memory and utilization (the GPU panels show "No GPU" on a CPU deployment) |

All dashboards auto-refresh every 5 seconds and show a 15-minute rolling window by default.

---

## Common Incidents

### High p99 latency (`HighP99Latency` alert)

**Symptoms:** p99 above 50 ms for 2+ minutes.

**Diagnosis:**

1. Open the **Latency** dashboard. Is the entire latency distribution elevated,
   or only the tail?
2. Check **Resources**: is GPU utilization at 100% and/or memory near the limit?
3. Check **Traffic**: has request rate increased beyond normal?
4. Check `cortex_queue_depth` — is the scheduler queue backing up?
5. Pull an OTel trace of a slow request to identify the slow stage
   (enqueue, `scheduler.dispatch`, or model forward).

**Common causes and fixes:**

| Cause | Fix |
|---|---|
| Traffic spike | Horizontal scale or activate rate limiting |
| GPU memory pressure | Reduce `CORTEX_MAX_BATCH` |
| Bad client sending oversized windows | Add per-session rate limiting |
| Recent bad deploy | Roll back (see below) |

### Error rate spike (`HighErrorRate` alert)

**Symptoms:** server-fault rate (`inference_error`, `request_timeout`,
`scheduler_not_running`) above 0.1% for 2+ minutes. Client errors (422, 429) are
not counted; see [`slo.md`](slo.md#how-slos-are-measured).

**Diagnosis:**

1. Filter structured logs by `error_type` (e.g., `inference_error`, `request_timeout`).
2. Pull OTel traces of failing requests to see which stage threw.
3. Cross-reference with recent deployments (`git log --oneline -10`).

**Common causes:**

- `inference_error` (HTTP 500): the batch the request was in failed. The scheduler
  logs one `worker_error` per failed batch with the exception, often an OOM, and
  keeps serving the next batch. Read the traceback first; restart only if every
  batch fails (for example a CUDA error that poisons the context).
- `request_timeout` (HTTP 504): the request outlived its deadline in the queue or
  the forward; look for a latency regression or a stalled worker.
- `scheduler_not_running` (HTTP 503): the scheduler loop has stopped and readiness
  reports not ready; restart the service.
- `queue_full` (HTTP 429) is not in this alert but shows the same overload: arrival
  rate > serving capacity; scale out or increase `CORTEX_MAX_BATCH` if the GPU has
  headroom.

### GPU OOM

**Symptoms:** `HighGPUMemory` alert (used memory above 90% of the device total for
2 minutes); `CUDA out of memory` in logs.

**Immediate mitigation:**

```bash
# Restart the service (releases all GPU memory)
docker compose restart cortex-engine
# or in Kubernetes:
kubectl rollout restart deployment/cortex -n cortex
```

**Tuning levers:**

```bash
# Reduce max batch (less peak activation memory)
CORTEX_MAX_BATCH=16
```

**Long-term:** inspect via `nvidia-smi dmon` and PyTorch memory snapshot:
`torch.cuda.memory._dump_snapshot("mem.pickle")`.

### Queue saturation (`QueueNearSaturation` alert)

**Symptoms:** `cortex_queue_depth` > 200 for 1+ minute.

**Fix:** Scale horizontally — add replicas behind a load balancer. Cortex-Engine
is stateless between requests; each replica runs an independent scheduler and
worker.

---

## Routine Operations

### Load a new model checkpoint

1. Train: `make train-xs` (or `train-s`, `train-m`; `train-fsdp` for multi-GPU). The
   checkpoint lands in `benchmarks/training/` under the name of the committed one
   for that recipe and seed, replacing it.
2. Score it on the val set without touching the reference report:
   `PYTHONPATH=. .venv/bin/python scripts/eval_trial_aligned.py --checkpoint <path> --out /tmp/eval.md`
   (the default `--out` overwrites `benchmarks/training/trial_aligned_causal.md`).
   Then check that the serving path gives the same R² as that offline score:
   `make verify-serving CKPT=<path>` (exits non-zero if they differ).
3. Deploy it. docker-compose mounts `benchmarks/training/` read-only at
   `/app/checkpoints` and passes `CORTEX_CHECKPOINT` through from the host:
   `CORTEX_CHECKPOINT=/app/checkpoints/<new>.pt make docker-up`. On Kubernetes, copy
   it to the checkpoint volume and `helm upgrade --set checkpoint.file=<new>.pt`
   (a rolling restart).

### Run a k6 load test

```bash
make docker-up

# In a separate terminal:
docker compose -f ops/docker/docker-compose.yml \
  --profile loadtest \
  run loadgen
```

Results stream to stdout; nothing is written to disk. Watch the Grafana
**Latency** dashboard for live system behavior under load. For a report with raw
JSON, use `scripts/load_test.py` (`make bench-serving`).

### Capture an inference profile

```bash
PYTHONPATH=. .venv/bin/python scripts/profile_inference.py \
  --device auto --batch-size 32 --events-per-sample 512
# Writes benchmarks/profiling/<device>/report.md (+ JSON, table, trace)
```

### Roll back a bad deploy

```bash
# Docker Compose
git checkout <previous-sha> -- ops/docker/docker-compose.yml
docker compose pull && docker compose up -d

# Kubernetes
helm rollback cortex -n cortex
```

### SLO burn-rate dashboard interpretation

The **Latency** panel "SLO budget burn" shows the latency SLO's burn over the last
hour, in multiples of the error budget:
- **< 1×**: healthy — burning error budget slower than it replenishes
- **1–6×**: investigate; the budget lasts more than 5 days at this rate
- **≥ 6× for 6 hours**: the slow-burn alert opens a ticket (budget gone in 5 days)
- **≥ 14.4× for 1 hour**: the fast-burn alert pages (budget gone in about 2 days)

Full SLO definitions: [`docs/slo.md`](slo.md).
