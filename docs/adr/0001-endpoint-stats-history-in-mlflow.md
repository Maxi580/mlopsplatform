# Endpoint Stats History lives in MLflow: vLLM traces over OTLP, `/metrics` sampled by the API

Status: accepted (2026-10-08)

## Context

An Endpoint's stats page read vLLM's Prometheus `/metrics` live, and the browser kept 15 minutes of readings while the page was open. Nothing was stored, so there was no history, nothing from before the page opened, and a pod restart reset every counter. We want stats over 1h, 24h, 7d and all of the last 30 days, even for stopped Endpoints, and a look at individual slow requests.

## Decision

Everything goes into the MLflow we already run. We add no Prometheus, Grafana, OTel Collector or Tempo.

- **Server Samples:** every 10 s, the API's reconcile loop reads each running Endpoint's `/metrics` and logs the curated values to MLflow as metrics of a Run.
  - Gauges such as KV-cache usage and running/waiting are stored as they are.
  - Counters become per-second rates over the interval.
  - Latency histograms (TTFT, time per output token, end-to-end, queue, prefill and decode) become p50, p95 and mean over the interval.
  - Idle intervals are skipped.
  - There is one Run per Endpoint per UTC day, in the experiment `endpoint/<name>`, and every chart on the stats page reads these Runs.
- **Request Traces:** vLLM on Endpoints sends one OpenTelemetry trace per request straight to MLflow's OTLP endpoint (`/v1/traces`) in the same experiment.
  - Traces drive only the per-request lists: the slowest and most recent 15.
  - Charts never aggregate traces. MLflow can't aggregate span attributes server-side, and reading every trace for a 30-day chart costs more the more traffic the Endpoint gets.
- **Retention:** 30 days.
  - Traces are hard-deleted.
  - Old day Runs are deleted, and a daily `mlflow gc` CronJob purges them.
  - Deleting an Endpoint removes its experiment and everything in it.

## Considered

- **Prometheus (+ Grafana):** the standard for metrics history and alerting, but it adds a service we don't need. MLflow already stores time series well enough for one team.
- **OTel metrics through a Collector:** vLLM already serves Prometheus metrics, so this only adds a hop and a service.
- **Building every chart from traces when the page loads:** exact percentiles, but it doesn't cover server state (KV cache, queue depth), and an "ALL" chart would read every trace of 30 days on each load.
