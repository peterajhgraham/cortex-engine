"""Pydantic schemas for the inference API."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# Upper bound on events per request.  A 600 ms window over 512 neurons at 5 ms
# bins has at most 61,440 nonzero bins; anything larger is malformed or abusive.
MAX_EVENTS_PER_REQUEST = 65_536


# MAX_EVENTS_PER_REQUEST x MAX_EVENT_VALUE (2**36) stays far inside int64, so
# the worker's per-token sums cannot overflow.
MAX_EVENT_VALUE = 2**20


class SpikeEvent(TypedDict):
    """A single spike event in a request window.

    Upper bounds on neuron_id and time_bin depend on the loaded model
    (max_neurons, max_time_bins) and are checked by the server against the live
    config before anything reaches the GPU. Events may repeat a
    (neuron_id, time_bin) and may be zero: the server sums values per
    (neuron, model token) and drops zero sums, as training does.

    `value` is capped far above any real per-bin spike count so that the
    server's int64 sum over a full request cannot overflow.

    A TypedDict, not a model: a window holds hundreds of events, and one object per
    event cost more than parsing the request.
    """

    neuron_id: Annotated[int, Field(ge=0)]
    time_bin: Annotated[int, Field(ge=0)]
    value: Annotated[int, Field(ge=0, le=MAX_EVENT_VALUE)]


class DecodeRequest(BaseModel):
    """Single decode request: spike events -> behavioral output."""

    request_id: str
    # Reserved: part of the API contract (k6, the demo and load_test send it),
    # but the server does not read it.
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
