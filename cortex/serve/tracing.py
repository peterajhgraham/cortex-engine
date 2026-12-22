"""OpenTelemetry distributed tracing.

Wraps the FastAPI app and carries each request's context into the scheduler,
so a slow request shows whether it waited in the queue or in its batch.

Spans:
    request           (FastAPI handler)
      └─ decode.schedule   (scheduler.submit: queue wait + inference; /decode only)
           └─ scheduler.dispatch  (worker.run_batch for the whole batch)

A batch is one dispatch span: a child of its first request's span, with a
link to every other request's. The forward pass runs on the worker's executor
thread, which does not inherit the context, so there is no span below dispatch.
"""

from __future__ import annotations

from typing import Any

from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from cortex.utils.logging import get_logger

log = get_logger(__name__)

_OTLPExporter: type[Any] | None = None
try:
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
        OTLPSpanExporter,
    )

    _OTLPExporter = OTLPSpanExporter
except ImportError:  # package not installed in dev; traces still created locally
    pass


def configure_tracing(service_name: str = "cortex-engine", endpoint: str | None = None) -> None:
    """Initialize OpenTelemetry tracing.

    Args:
        service_name: Service identifier shown in traces.
        endpoint: OTLP gRPC collector endpoint (e.g., "http://otel-collector:4317").
                  If None, spans are created but not exported — useful for local dev.
    """
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    if endpoint and _OTLPExporter is not None:
        exporter = _OTLPExporter(endpoint=endpoint, insecure=True)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        log.info("tracing_configured", endpoint=endpoint)
    elif endpoint:
        log.warning(
            "tracing_otlp_unavailable",
            detail="opentelemetry-exporter-otlp-proto-grpc not installed; "
            "install it or run `pip install cortex-engine[otlp]`",
        )
    else:
        log.info("tracing_no_export", detail="spans created but not exported")

    trace.set_tracer_provider(provider)


def instrument_fastapi(app: Any) -> None:
    """Auto-instrument a FastAPI application with OTel middleware."""
    FastAPIInstrumentor.instrument_app(app)


def get_tracer(name: str) -> trace.Tracer:
    return trace.get_tracer(name)
