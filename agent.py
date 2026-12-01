"""The agent: plan -> act -> observe -> (re-plan) -> validated structured report."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .errors import LLMUnavailable, ToolError, TransientToolError
from .llm import LLM, ToolCall
from .prompts import EXECUTOR_SYSTEM, FINALIZE_PROMPT, PLANNER_SYSTEM
from .report import SUBMIT_REPORT_SCHEMA, UPDATE_PLAN_SCHEMA, validate_report
from .trace import Tracer

MAX_OBSERVATION_CHARS = 14000
FORCED_SUBMIT = {"type": "function", "function": {"name": "submit_report"}}


@dataclass
class RunResult:
    status: str  # complete | partial | failed
    report: dict
    plan: dict
    stats: dict = field(default_factory=dict)


def parse_plan(text: str) -> dict:
    """Extract and validate the planner's JSON (tolerates code fences and stray prose)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    try:
        plan = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps or not all(isinstance(s, dict) and s.get("description") for s in steps):
        raise ValueError("'steps' must be a non-empty list of objects with a 'description'")
    plan.setdefault("objective", "")
    plan.setdefault("assumptions", [])
    return plan


class Agent:
    def __init__(self, llm: LLM, toolbox, settings: Settings, tracer: Tracer | None = None,
                 sleep=time.sleep):
        self.llm, self.toolbox, self.s = llm, toolbox, settings
        self.tracer = tracer or Tracer(echo=False)
        self._sleep = sleep
        self.schemas = toolbox.schemas() + [UPDATE_PLAN_SCHEMA, SUBMIT_REPORT_SCHEMA]
        self.plan: dict = {}
        self.report: dict | None = None
        self.stats = {"llm_turns": 0, "tool_calls": 0, "tool_failures": 0, "retries": 0, "replans": 0}
        self._touched: set[str] = set()
        self._actions: list[str] = []
        self._repo = "unknown"

    # ------------------------------------------------------------------ planning
    def make_plan(self, goal: str) -> dict:
        messages = [{"role": "system", "content": PLANNER_SYSTEM.format(tools=self.toolbox.describe())},
                    {"role": "user", "content": goal}]
        for _ in range(3):
            turn = self.llm.chat(messages)
            self.stats["llm_turns"] += 1
            try:
                return parse_plan(turn.content or "")
            except ValueError as exc:
                self.tracer.emit("error", message=f"planner output rejected: {exc}")
                messages += [turn.to_message(), {"role": "user",
                             "content": f"Invalid plan ({exc}). Reply with the JSON object only."}]
        self.tracer.emit("error", message="planner failed 3 times; continuing with an open-ended plan")
        return {"objective": goal, "assumptions": ["Planner failed; agent will plan adaptively."],
                "steps": [{"id": 1, "description": "Investigate adaptively, then submit_report", "tool": None}]}

    # ------------------------------------------------------------------ main loop
    def run(self, goal: str) -> RunResult:
        try:
            self.plan = self.make_plan(goal)
            self.tracer.emit("plan", plan=self.plan)
            return self._execute(goal)
        except LLMUnavailable as exc:
            self.tracer.emit("error", message=str(exc))
            return self._result("failed", self._fallback_report(f"LLM unavailable: {exc}"))

    def _execute(self, goal: str) -> RunResult:
        task = (f"GOAL: {goal}\n\nYOUR PLAN (revise with update_plan if needed):\n"
                f"{json.dumps(self.plan, indent=2)}")
        messages: list[dict[str, Any]] = [{"role": "system", "content": EXECUTOR_SYSTEM},
                                          {"role": "user", "content": task}]
        nudges = failures_in_row = 0
        reason = f"The step budget ({self.s.max_steps}) is exhausted."
        for step in range(1, self.s.max_steps + 1):
            if step == self.s.max_steps - 2:
                messages.append({"role": "user", "content": "Only 3 steps remain. Wrap up and call "
                                 "submit_report now."})
            turn = self.llm.chat(messages, tools=self.schemas)
            self.stats["llm_turns"] += 1
            messages.append(turn.to_message())
            if turn.content:
                self.tracer.emit("thought", step=step, text=turn.content)
            if not turn.tool_calls:
                nudges += 1
                self.tracer.emit("nudge", step=step, text="model produced no tool call")
                if nudges > self.s.max_nudges:
                    reason = "The model repeatedly stopped without calling a tool."
                    break
                messages.append({"role": "user", "content": "No tool call detected. Continue with a "
                                 "tool call, or call submit_report if you are finished."})
                continue
            for call in turn.tool_calls:
                ok, content = self._dispatch(step, call)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                failures_in_row = 0 if ok else failures_in_row + 1
                if self.report is not None:
                    return self._result("complete", self.report)
            if failures_in_row >= self.s.max_consecutive_failures:
                self.tracer.emit("nudge", step=step, text=f"{failures_in_row} consecutive failures")
                messages.append({"role": "user", "content": "Several tool calls failed in a row. Step "
                                 "back: change approach, call update_plan, or submit what you have."})
                failures_in_row = 0
        return self._finalize(messages, reason)

    # ------------------------------------------------------------------ tool dispatch
    def _dispatch(self, step: int, call: ToolCall) -> tuple[bool, str]:
        name = call.name
        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as exc:
            return self._fail(step, name, f"Arguments were not valid JSON ({exc}). "
                                          "Re-send the call with a single valid JSON object.")
        if not isinstance(args, dict):
            return self._fail(step, name, "Arguments must be a JSON object.")
        self.tracer.emit("tool_call", step=step, name=name, args=args)
        self.stats["tool_calls"] += 1
        try:
            if name == "submit_report":
                data = self._submit_report(args)
            elif name == "update_plan":
                data = self._update_plan(args)
            else:
                data = self._call_with_retries(step, name, args)
                self._record_touch(name, args)
        except ToolError as exc:
            return self._fail(step, name, str(exc), args)
        self._actions.append(f"{name}({self._arg_brief(args)}) -> ok")
        text = json.dumps({"ok": True, "data": data}, default=str)
        if len(text) > MAX_OBSERVATION_CHARS:
            text = text[:MAX_OBSERVATION_CHARS] + ' ... [observation truncated]"}'
        self.tracer.emit("tool_result", step=step, name=name, ok=True, summary=text)
        return True, text

    def _call_with_retries(self, step: int, name: str, args: dict) -> Any:
        for attempt in range(self.s.tool_retries + 1):
            try:
                return self.toolbox.call(name, args)
            except TransientToolError as exc:
                if attempt == self.s.tool_retries:
                    raise ToolError(f"{exc} (still failing after {attempt + 1} attempts)") from exc
                delay = 0.5 * 2 ** attempt
                self.stats["retries"] += 1
                self.tracer.emit("retry", step=step, text=f"{name}: {exc}; retry {attempt + 1} in {delay:.1f}s")
                self._sleep(delay)

    def _fail(self, step: int, name: str, message: str, args: dict | None = None) -> tuple[bool, str]:
        self.stats["tool_failures"] += 1
        self._actions.append(f"{name}({self._arg_brief(args or {})}) -> FAILED: {message[:120]}")
        self.tracer.emit("tool_result", step=step, name=name, ok=False, summary=message)
        return False, json.dumps({"ok": False, "error": message})

    def _submit_report(self, args: dict) -> dict:
        problems = validate_report(args)
        if problems:
            raise ToolError("Report rejected: " + "; ".join(problems) + ". Fix these and call submit_report again.")
        self.report = args
        self.tracer.emit("report", text="report accepted")
        return {"status": "accepted"}

    def _update_plan(self, args: dict) -> dict:
        steps, why = args.get("steps"), args.get("reason", "")
        if not isinstance(steps, list) or not steps or not all(isinstance(s, str) for s in steps):
            raise ToolError("'steps' must be a non-empty list of strings.")
        self.plan = {**self.plan, "steps": [{"id": i, "description": s} for i, s in enumerate(steps, 1)]}
        self.stats["replans"] += 1
        self.tracer.emit("plan", plan=self.plan, reason=why)
        return {"status": "plan updated"}

    def _record_touch(self, name: str, args: dict) -> None:
        if "repo_url" in args:
            self._repo = args["repo_url"]
        if name in ("read_file", "analyze_python_file") and isinstance(args.get("path"), str):
            self._touched.add(args["path"])

    @staticmethod
    def _arg_brief(args: dict) -> str:
        return ", ".join(f"{k}={str(v)[:50]}" for k, v in args.items() if k != "repo_url")

    # ------------------------------------------------------------------ graceful degradation
    def _finalize(self, messages: list[dict], reason: str) -> RunResult:
        self.tracer.emit("finalize", reason=reason)
        messages.append({"role": "user", "content": FINALIZE_PROMPT.format(reason=reason)})
        for _ in range(2):
            turn = self.llm.chat(messages, tools=[SUBMIT_REPORT_SCHEMA], tool_choice=FORCED_SUBMIT)
            self.stats["llm_turns"] += 1
            messages.append(turn.to_message())
            if not turn.tool_calls:
                messages.append({"role": "user", "content": "You must call submit_report."})
                continue
            for call in turn.tool_calls:
                _, content = self._dispatch(0, call)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
            if self.report is not None:
                return self._result("partial", self.report)
        return self._result("failed", self._fallback_report(reason))

    def _fallback_report(self, reason: str) -> dict:
        """Built from the trace, not by the model. Used only when the model cannot finish."""
        return {
            "summary": f"The run ended before the agent produced a validated report ({reason}). "
                       "The facts below were collected mechanically from the trace; no findings were made.",
            "repository": self._repo, "files_reviewed": sorted(self._touched), "issues": [],
            "actions_taken": self._actions[-15:] or ["No tool calls completed."],
            "assumptions_and_limitations": [reason],
        }

    def _result(self, status: str, report: dict) -> RunResult:
        return RunResult(status=status, report=report, plan=self.plan, stats=dict(self.stats))
