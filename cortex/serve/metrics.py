"""Prometheus metrics for the inference server.

Naming follows the Prometheus convention: lowercase_with_underscores, units in
the metric name (e.g., _seconds, _bytes), counters end in _total.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# Request flow
REQUEST_COUNTER = Counter(
    "cortex_requests_total",
    "Total inference requests received",
    ["endpoint"],
)

# endpoint="decode": every POST /decode; endpoint="stream": each answered
# WebSocket frame. The SLO alerts and the latency dashboard read this; they need
# a bucket edge at the 10 ms target and enough edges around it to place a p99.
REQUEST_LATENCY = Histogram(
    "cortex_request_latency_seconds",
    "Server-side request latency: validation, queue wait and inference",
    ["endpoint"],
    buckets=(0.001, 0.002, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

# Queue and scheduler
QUEUE_DEPTH = Gauge("cortex_queue_depth", "Pending requests in scheduler queue")
QUEUE_WAIT = Histogram(
    "cortex_queue_wait_seconds",
    "Time a request waits in the scheduler queue before inference begins",
    buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

# Inference
INFERENCE_LATENCY = Histogram(
    "cortex_inference_latency_seconds",
    "Time spent inside the inference worker (no queueing)",
    buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
BATCH_SIZE = Histogram(
    "cortex_batch_size",
    "Size of each batch executed by the inference worker",
    buckets=(1, 2, 4, 8, 16, 32, 64),
)
# path="compiled": a bucketed torch.compile forward (CORTEX_COMPILE); path="eager"
# otherwise, including batches too large for every bucket.
FORWARD_PASSES = Counter(
    "cortex_forward_passes_total", "Model forward passes by execution path", ["path"]
)

# Resources
GPU_MEMORY_USED = Gauge("cortex_gpu_memory_used_bytes", "GPU memory allocated by tensors")
GPU_MEMORY_TOTAL = Gauge("cortex_gpu_memory_total_bytes", "Total memory of the serving GPU")
GPU_UTILIZATION = Gauge(
    "cortex_gpu_utilization_percent", "GPU utilization from NVML, sampled once a second"
)

# Errors
ERROR_COUNTER = Counter(
    "cortex_errors_total",
    "Total errors by type",
    ["error_type"],
)
