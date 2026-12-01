# Write-up: Repo Review Agent

**Goal and scope.** Given a GitHub URL in natural language, the agent plans, inspects the repo live
(GitHub API plus local AST analysis), and returns a validated JSON/Markdown review. I chose repository review
because it needs no provided data, has objective signals (metrics, line numbers) that make hallucination
detectable, and makes failures easy to induce.

## Design decisions
- **Separate planning call, then an execution loop.** The plan is shown before any tool runs and is passed to
  the executor, which can revise it via `update_plan`. This keeps the plan legible while letting the agent adapt.
- **Native tool calling, no framework.** The loop is ~150 lines, so every control decision (budgets, nudges,
  retries, finalisation) is explicit and testable. Provider-agnostic via the OpenAI-compatible API.
- **Errors are observations, not exceptions.** Tool failures, malformed arguments and rejected reports are
  returned to the model so it can correct itself. Only transient infrastructure errors are retried
  automatically, with exponential backoff, because retrying is not a reasoning decision.
- **Grounding by construction.** `read_file` returns numbered lines, `analyze_python_file` returns measured
  values, and the report schema asks for evidence per issue. The LLM interprets; tools measure.
- **Report as a validated tool call.** Schema validation rejects incomplete reports and the model must fix them,
  which gives reliable structure without brittle output parsing.
- **Degrade gracefully.** Step-budget exhaustion forces a final `submit_report` (status `partial`); if even that
  fails, a mechanical report states plainly that no findings were made (status `failed`).
- **Testing.** A scripted fake LLM tests the control flow deterministically (26 tests, no network). Fault
  injection (`--inject-failure`) demonstrates the same recovery paths against a real model.

## Limitations
- Static analysis covers Python only; findings come from a sampled subset of files.
- Complexity is approximated; there is no execution of the repo's own tests or linters.
- Full message history is retained (no summarisation), so very long runs could hit context limits.
- Review quality depends on the chosen model; small local models may need a higher step budget.
- The assignment-level evaluation of the agent's *findings* (precision/recall) is not automated.

## With more time
- Context compaction and an evidence store so the report can be cross-checked against tool outputs.
- Run linters/tests in a sandbox (ruff, pytest) as additional tools; support JS/TS and Go.
- An automatic evaluation harness: seed known defects into a synthetic repo and score recall/false positives.
- Parallel tool calls, response caching across runs, and a small web UI that streams the trace.
