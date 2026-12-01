"""Pydantic schemas for the inference API."""

from __future__ import annotations

from pydantic import BaseModel, Field

# Upper bound on events per request.  A 600 ms window over 512 neurons at 5 ms
# bins has at most 61,440 nonzero bins; anything larger is malformed or abusive.
MAX_EVENTS_PER_REQUEST = 65_536


class SpikeEvent(BaseModel):
    """A single spike event in a request window.

    Only lower bounds are enforced here.  Upper bounds depend on the loaded
    model (max_neurons, max_time_bins) and are checked by the server against
    the live config before anything reaches the GPU.
    """

    neuron_id: int = Field(..., ge=0)
    time_bin: int = Field(..., ge=0)
    value: int = Field(..., ge=0)


class DecodeRequest(BaseModel):
    """Single decode request: spike events -> behavioral output."""

    request_id: str
    session_id: str
    events: list[SpikeEvent] = Field(..., max_length=MAX_EVENTS_PER_REQUEST)
    deadline_ms: int | None = Field(None, gt=0, description="Override default SLO deadline")


class DecodeResponse(BaseModel):
    """Decoded behavioral output."""

    request_id: str
    behavior: list[float]  # length == config.behavior_dim
    latency_ms: float
    queue_wait_ms: float
    inference_ms: float


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool = Field(..., description="True only when trained weights are loaded")
    weights_source: str = Field(..., description="checkpoint | random | none")
    queue_depth: int
    input_bin_ms: int | None = Field(None, description="Width of a request time_bin")
    token_bin_ms: int | None = Field(None, description="Model token width; input is re-binned")


class StreamFrame(BaseModel):
    """A single frame in a streaming decode session.

    The websocket protocol sends one of these per inference window; the client
    receives a corresponding StreamResponse.
    """

    sequence_number: int
    events: list[SpikeEvent] = Field(..., max_length=MAX_EVENTS_PER_REQUEST)


class StreamError(BaseModel):
    """Per-frame error on the streaming endpoint; the session stays open."""

    sequence_number: int | None
    status: int
    error: str


class StreamResponse(BaseModel):
    sequence_number: int
    behavior: list[float]
    latency_ms: float
