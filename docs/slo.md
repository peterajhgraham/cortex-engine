# Service Level Objectives

This document defines the SLOs for Cortex-Engine and the methodology for
detecting and responding to SLO burn.

## Why SLOs

A real-time BCI inference system has hard latency budgets imposed by physiology:
neural decoders must respond fast enough that the closed-loop interaction feels
natural to the user. We define SLOs that reflect those constraints and operate
the system against them.

## Defined SLOs

| SLO | Target | Measurement window | Error budget |
|---|---|---|---|
| **Latency** | 99% of requests complete in <50ms | Rolling 30 days | 1% of requests |
| **Availability** | 99.9% of requests succeed (no server fault: 500, 503, 504) | Rolling 30 days | 0.1% of requests, about 43 minutes/month of full outage |
| **Throughput capacity** | Sustain 1000 req/s without degradation | Steady state | n/a (capacity, not SLO) |

"Requests" are `/decode` calls and `/stream` frames. Client errors (422 for an
invalid event or frame, 429 when the queue is full) do not count against
availability: they are the server refusing bad or excess input, not failing.

The 50ms latency SLO is set higher than the 30ms target so we have headroom for
operational drift before customer impact. The k6 load test
(`ops/k6/load_test.js`) checks the stricter 30 ms target (`p(99)<30`), not the
50 ms SLO.

## How SLOs Are Measured

All SLOs are measured from Prometheus metrics scraped from the inference server
(`[5m]` below; the burn-rate rules use the windows listed further down):

- Latency, share of slow requests: `1 - sum(rate(cortex_request_latency_seconds_bucket{le="0.05"}[5m])) / sum(rate(cortex_request_latency_seconds_count[5m]))`
- Availability, share of failed requests: `sum(rate(cortex_errors_total{error_type=~"inference_error|request_timeout|scheduler_not_running"}[5m])) / sum(rate(cortex_requests_total{endpoint=~"decode|stream"}[5m]))`
- Throughput: `sum(rate(cortex_requests_total{endpoint=~"decode|stream"}[5m]))`

`worker_error` is left out of the availability numerator because a failed batch
already counts once per request as `inference_error`.

## SLO Burn

Burn rate measures how fast we are consuming the error budget. Defined as:

    burn_rate = error_rate / SLO_threshold

Where `error_rate` is the share of bad requests in the current window and
`SLO_threshold` is `1 - SLO_target` (0.001 for availability, 0.01 for latency).

A burn rate of 1.0 means we are consuming budget exactly at the rate that lasts
the full 30 days. A burn rate of 14.4 spends the whole budget in about 2 days
(2% of it per hour); a burn rate of 6 spends it in 5 days.

### Multi-window, multi-burn-rate alerting

Following Google SRE Workbook patterns, each SLO has two rules, and each rule
fires only when both its long and its short window burn above the threshold (the
short window makes the alert clear soon after the problem stops):

- **Fast burn** (page, `severity: critical`): 14.4× over 1 hour and 5 minutes,
  2% of the monthly budget spent in that hour
- **Slow burn** (ticket, `severity: warning`): 6× over 6 hours and 30 minutes,
  5% of the monthly budget spent in those 6 hours

The four rules (`AvailabilityBurnRateFast`, `AvailabilityBurnRateSlow`,
`LatencyBurnRateFast`, `LatencyBurnRateSlow`) live in `ops/docker/alerts.yml`
next to the threshold alerts (`HighP99Latency`, `HighErrorRate`,
`QueueNearSaturation`, `HighGPUMemory`). Prometheus evaluates them; the compose
stack configures no Alertmanager, so routing pages and tickets is left to the
deployment.

## Response Procedure

When an SLO alert fires:

1. Check the Grafana dashboards: traffic spike, latency regression, GPU saturation, queue depth
2. Identify the proximate cause from the dashboard signals
3. Mitigate before debugging: scale out, throttle the noisy client, roll back recent deployment
4. Once mitigated, root cause and write up

## Error Budget Policy

If we burn through 100% of a monthly budget:

- Feature work pauses
- All capacity goes to reliability fixes until budget recovers above 50%

This is the lever that prevents reliability and feature velocity from chronically
trading off in favor of features.
