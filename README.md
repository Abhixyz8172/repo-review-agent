# Sample runs

Generate them with your own API key (they are real LLM runs, so they are not checked in pre-baked):

```bash
./scripts/run_samples.sh            # or: REPO_URL=https://github.com/<you>/<repo> ./scripts/run_samples.sh
```

| Run | What it shows |
|---|---|
| `run1_normal` | Plan -> tool calls -> report on a healthy run |
| `run2_transient_timeout` | `read_file` times out once: the orchestrator retries with backoff (`RETRY` lines) |
| `run3_tool_outage` | `read_file` is permanently down: the model must route around it or report the gap |

Each folder contains `transcript.txt` (human readable), `trace.jsonl` (every event), `report.md`, `report.json`.
To also demo a hard (non-retryable) error: `python -m repo_agent "<goal>" --inject-failure tool_error`.
