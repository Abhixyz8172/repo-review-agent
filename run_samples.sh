#!/usr/bin/env bash
# Generates the three sample runs (real LLM calls; needs LLM_API_KEY in .env).
# Output lands in samples/<run>/ : transcript.txt, trace.jsonl, report.md, report.json
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_URL="${REPO_URL:-https://github.com/pallets/click}"
GOAL="Review ${REPO_URL} for code-quality issues and suggest concrete fixes. Focus on the most important problems."

python -m repo_agent "$GOAL" --quiet --out-dir samples/run1_normal
python -m repo_agent "$GOAL" --quiet --inject-failure transient  --out-dir samples/run2_transient_timeout
python -m repo_agent "$GOAL" --quiet --inject-failure persistent --out-dir samples/run3_tool_outage
echo "Done. See samples/*/transcript.txt and samples/*/report.md"
