"""Schema, validation and rendering for the final structured report."""
from __future__ import annotations

from typing import Any

SEVERITIES = ("low", "medium", "high")

SUBMIT_REPORT_SCHEMA = {"type": "function", "function": {
    "name": "submit_report",
    "description": "Submit the FINAL structured review report. Call exactly once, when done. "
                   "The report is validated; if it is rejected, fix the listed problems and resubmit.",
    "parameters": {"type": "object", "additionalProperties": False, "properties": {
        "summary": {"type": "string", "description": "3-6 sentence overall assessment."},
        "repository": {"type": "string"},
        "files_reviewed": {"type": "array", "items": {"type": "string"}},
        "issues": {"type": "array", "items": {"type": "object", "properties": {
            "file": {"type": "string"},
            "line": {"type": "integer", "description": "Line seen in tool output."},
            "severity": {"type": "string", "enum": list(SEVERITIES)},
            "category": {"type": "string", "description": "e.g. complexity, error-handling, security"},
            "description": {"type": "string"},
            "evidence": {"type": "string", "description": "Metric or code you actually observed."},
            "suggested_fix": {"type": "string"}},
            "required": ["file", "severity", "category", "description", "suggested_fix"]}},
        "actions_taken": {"type": "array", "items": {"type": "string"},
                          "description": "What you did and why, in order, including failures and recoveries."},
        "assumptions_and_limitations": {"type": "array", "items": {"type": "string"}}},
        "required": ["summary", "repository", "files_reviewed", "issues", "actions_taken",
                     "assumptions_and_limitations"]}}}

UPDATE_PLAN_SCHEMA = {"type": "function", "function": {
    "name": "update_plan",
    "description": "Revise your plan when something unexpected happened (tool failure, new finding, "
                   "wrong assumption). Give the reason and the new ordered list of remaining steps.",
    "parameters": {"type": "object", "additionalProperties": False, "properties": {
        "reason": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "string"}}},
        "required": ["reason", "steps"]}}}


def validate_report(report: Any) -> list[str]:
    if not isinstance(report, dict):
        return ["report must be a JSON object"]
    problems: list[str] = []
    for key in ("summary", "repository"):
        if not isinstance(report.get(key), str) or not report[key].strip():
            problems.append(f"'{key}' must be a non-empty string")
    for key in ("files_reviewed", "actions_taken", "assumptions_and_limitations"):
        value = report.get(key)
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            problems.append(f"'{key}' must be a list of strings")
    if isinstance(report.get("actions_taken"), list) and not report["actions_taken"]:
        problems.append("'actions_taken' must not be empty")
    issues = report.get("issues")
    if not isinstance(issues, list):
        problems.append("'issues' must be a list")
    else:
        for i, issue in enumerate(issues):
            if not isinstance(issue, dict):
                problems.append(f"issues[{i}] must be an object")
                continue
            for key in ("file", "category", "description", "suggested_fix"):
                if not isinstance(issue.get(key), str) or not issue[key].strip():
                    problems.append(f"issues[{i}].{key} must be a non-empty string")
            if issue.get("severity") not in SEVERITIES:
                problems.append(f"issues[{i}].severity must be one of {list(SEVERITIES)}")
            if "line" in issue and not isinstance(issue["line"], int):
                problems.append(f"issues[{i}].line must be an integer")
    return problems


def render_markdown(report: dict, stats: dict, plan: dict, status: str) -> str:
    out = [f"# Repository review: {report.get('repository', '?')}", "",
           f"**Run status:** `{status}`", "", "## Summary", "", report.get("summary", ""), ""]
    out += ["## Plan (as produced before acting)", ""]
    out += [f"{i}. {s.get('description', s)}" for i, s in enumerate(plan.get("steps", []), 1)]
    out += ["", f"## Issues ({len(report.get('issues', []))})", ""]
    order = {s: i for i, s in enumerate(reversed(SEVERITIES))}
    for issue in sorted(report.get("issues", []), key=lambda x: order.get(x.get("severity"), 9)):
        where = issue.get("file", "?") + (f":{issue['line']}" if issue.get("line") else "")
        out += [f"### [{issue.get('severity', '?').upper()}] {issue.get('category', '')} - `{where}`", "",
                issue.get("description", ""), ""]
        if issue.get("evidence"):
            out += [f"*Evidence:* {issue['evidence']}", ""]
        out += [f"*Suggested fix:* {issue.get('suggested_fix', '')}", ""]
    out += ["## Files reviewed", ""] + [f"- `{f}`" for f in report.get("files_reviewed", [])]
    out += ["", "## What the agent did and why", ""]
    out += [f"{i}. {a}" for i, a in enumerate(report.get("actions_taken", []), 1)]
    out += ["", "## Assumptions and limitations", ""]
    out += [f"- {x}" for x in report.get("assumptions_and_limitations", [])]
    out += ["", "## Run statistics", "", "```json", __import__("json").dumps(stats, indent=2), "```", ""]
    return "\n".join(out)
