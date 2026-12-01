"""Deliberate failure injection, used to demonstrate and test recovery behaviour."""
from __future__ import annotations

from .errors import ToolError, TransientToolError

MODES = ("transient", "tool_error", "persistent")


class FaultInjectingToolbox:
    """Wraps a toolbox and breaks one tool on purpose.

    transient   - first call raises a timeout; the orchestrator should retry with backoff.
    tool_error  - first call returns a hard error; the LLM must notice and adapt.
    persistent  - the tool never works; the agent must route around it or report the gap.
    """

    def __init__(self, inner, mode: str, target: str = "read_file"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.inner, self.mode, self.target, self.calls = inner, mode, target, 0

    def schemas(self):
        return self.inner.schemas()

    def describe(self):
        return self.inner.describe()

    def call(self, name, args):
        if name == self.target:
            self.calls += 1
            if self.mode == "transient" and self.calls == 1:
                raise TransientToolError("[injected fault] upstream timeout")
            if self.mode == "tool_error" and self.calls == 1:
                raise ToolError("[injected fault] upstream returned a corrupted response for this "
                                "file. Retry, or choose another file or tool.")
            if self.mode == "persistent":
                raise ToolError(f"[injected fault] {self.target} service is unavailable")
        return self.inner.call(name, args)
