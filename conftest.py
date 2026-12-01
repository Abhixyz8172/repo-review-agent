import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

from repo_agent.config import Settings
from repo_agent.errors import ToolError
from repo_agent.llm import AssistantTurn, ToolCall


class FakeLLM:
    """Scripted LLM: returns pre-baked turns in order. Used only in tests."""

    def __init__(self, turns):
        self.turns, self.calls = list(turns), []

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls.append({"messages": list(messages), "tools": tools, "tool_choice": tool_choice})
        assert self.turns, "FakeLLM ran out of scripted turns"
        return self.turns.pop(0)


class FakeToolbox:
    def __init__(self, handlers):
        self.handlers, self.log = handlers, []

    def schemas(self):
        return [{"type": "function", "function": {"name": n, "description": "x",
                 "parameters": {"type": "object", "properties": {}}}} for n in self.handlers]

    def describe(self):
        return "\n".join(f"- {n}" for n in self.handlers)

    def call(self, name, args):
        self.log.append((name, args))
        if name not in self.handlers:
            raise ToolError(f"Unknown tool {name}")
        return self.handlers[name](args)


PLAN_JSON = json.dumps({"objective": "review repo", "assumptions": [],
                        "steps": [{"id": 1, "description": "list files", "tool": "list_files"},
                                  {"id": 2, "description": "submit report", "tool": "submit_report"}]})


def plan_turn(text=PLAN_JSON):
    return AssistantTurn(content=text)


def call(name, args, cid="c1", raw=None):
    return AssistantTurn(tool_calls=[ToolCall(cid, name, raw if raw is not None else json.dumps(args))])


def good_report(**over):
    r = {"summary": "Looks fine.", "repository": "https://github.com/o/r", "files_reviewed": ["a.py"],
         "issues": [{"file": "a.py", "line": 3, "severity": "medium", "category": "complexity",
                     "description": "Too complex", "suggested_fix": "Split it"}],
         "actions_taken": ["listed files", "analysed a.py"], "assumptions_and_limitations": ["small sample"]}
    r.update(over)
    return r


@pytest.fixture
def settings():
    return Settings(max_steps=6, max_nudges=3, tool_retries=2)


@pytest.fixture
def no_sleep():
    delays = []
    return delays, delays.append
