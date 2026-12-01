"""Run tracer: prints a readable planning/execution trace and stores machine-readable events."""
from __future__ import annotations

import json
import os
import time
from typing import Any


class Tracer:
    def __init__(self, out_dir: str | None = None, echo: bool = True):
        self.echo, self.out_dir, self.events = echo, out_dir, []
        self._t0 = time.time()
        self._lines: list[str] = []
        self._fh = None
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            self._fh = open(os.path.join(out_dir, "trace.jsonl"), "w", encoding="utf-8")

    def emit(self, kind: str, **data: Any) -> None:
        event = {"t": round(time.time() - self._t0, 2), "kind": kind, **data}
        self.events.append(event)
        if self._fh:
            self._fh.write(json.dumps(event, default=str)[:20000] + "\n")
            self._fh.flush()
        line = self._format(kind, data)
        self._lines.append(line)
        if self.echo:
            print(line, flush=True)

    @staticmethod
    def _short(value: Any, limit: int = 260) -> str:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        text = " ".join(text.split())
        return text if len(text) <= limit else text[:limit] + " ..."

    def _format(self, kind: str, d: dict) -> str:
        s = self._short
        if kind == "plan":
            rows = [f"  {i}. {st.get('description', st)}" for i, st in enumerate(d["plan"].get("steps", []), 1)]
            head = "PLAN (revised: " + d["reason"] + ")" if d.get("reason") else "PLAN"
            tail = [f"  assumption: {a}" for a in d["plan"].get("assumptions", [])]
            return "\n".join([f"=== {head}: {d['plan'].get('objective', '')}"] + rows + tail)
        labels = {"thought": "THINK", "tool_call": "CALL ", "retry": "RETRY", "nudge": "NUDGE",
                  "finalize": "FINAL", "error": "ERROR", "report": "REPORT"}
        step = f"[step {d['step']:>2}] " if "step" in d else "          "
        if kind == "tool_call":
            return f"{step}CALL   {d['name']}({s(d['args'], 200)})"
        if kind == "tool_result":
            tag = "OK    " if d["ok"] else "FAILED"
            return f"{step}{tag} {d['name']} -> {s(d['summary'])}"
        body = d.get("text") or d.get("message") or d.get("reason") or ""
        return f"{step}{labels.get(kind, kind.upper()):<6} {s(body)}"

    def close(self) -> None:
        if self._fh:
            self._fh.close()
        if self.out_dir:
            with open(os.path.join(self.out_dir, "transcript.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(self._lines) + "\n")
