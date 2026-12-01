import json

import pytest
import requests

from repo_agent.config import Settings
from repo_agent.errors import ToolError, TransientToolError
from repo_agent.faults import FaultInjectingToolbox
from repo_agent.report import validate_report
from repo_agent.tools import GitHubClient, Toolbox, analyze_source, parse_repo_url

SAMPLE = '''
import os
from math import *

def risky(items=[], flag=False):
    try:
        for i in items:
            if i:
                while flag:
                    if i > 1 and flag:
                        eval("1+1")
    except:
        pass

def documented():
    """Has a docstring."""
    return 1  # TODO: simplify
'''


@pytest.mark.parametrize("url,expected", [
    ("https://github.com/pallets/click", ("pallets", "click")),
    ("https://github.com/pallets/click.git", ("pallets", "click")),
    ("github.com/psf/requests/tree/main/src", ("psf", "requests")),
    ("https://github.com/socketio/socket.io", ("socketio", "socket.io")),
])
def test_parse_repo_url(url, expected):
    assert parse_repo_url(url) == expected


def test_parse_repo_url_rejects_garbage():
    with pytest.raises(ToolError):
        parse_repo_url("https://example.com/foo")


def test_analyze_source_finds_objective_smells():
    result = analyze_source(SAMPLE)
    kinds = {s["kind"] for s in result["smells"]}
    assert {"bare_except", "mutable_default_argument", "wildcard_import", "eval_call"} <= kinds
    worst = result["most_complex_functions"][0]
    assert worst["name"] == "risky" and worst["max_nesting"] >= 4 and not worst["has_docstring"]
    assert result["functions_without_docstring"] == 1
    assert result["todo_comment_lines"]


def test_analyze_source_reports_syntax_errors():
    assert analyze_source("def broken(:\n")["syntax_error"]["line"] == 1


class FakeResponse:
    def __init__(self, status=200, body=None, text="", headers=None):
        self.status_code, self._body, self.text, self.headers = status, body, text, headers or {}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, routes):
        self.routes, self.requests = routes, []

    def get(self, url, **kw):
        self.requests.append(url)
        for suffix, response in self.routes.items():
            if url.endswith(suffix):
                if isinstance(response, Exception):
                    raise response
                return response
        return FakeResponse(404)


def toolbox_with(routes):
    s = Settings()
    return Toolbox(s, GitHubClient(s, FakeSession(routes)))


def test_read_file_numbers_lines_and_truncates():
    text = "\n".join(f"line {i}" for i in range(1, 400))
    tb = toolbox_with({"/contents/a.py": FakeResponse(text=text)})
    out = tb.call("read_file", {"repo_url": "https://github.com/o/r", "path": "a.py", "max_chars": 500})
    assert out["content"].startswith("1: line 1") and out["truncated"] and out["total_lines"] == 399


def test_list_files_filters_and_sorts_by_size():
    tree = {"tree": [{"path": "a.py", "type": "blob", "size": 5}, {"path": "b.py", "type": "blob", "size": 50},
                     {"path": "c.md", "type": "blob", "size": 99}, {"path": "src", "type": "tree"}]}
    tb = toolbox_with({"/repos/o/r": FakeResponse(body={"default_branch": "main"}),
                       "/git/trees/main": FakeResponse(body=tree)})
    out = tb.call("list_files", {"repo_url": "https://github.com/o/r", "extension": ".py"})
    assert [f["path"] for f in out["files"]] == ["b.py", "a.py"]


def test_http_errors_are_classified():
    url = "https://github.com/o/r"
    cases = {
        requests.Timeout(): TransientToolError,
        FakeResponse(503): TransientToolError,
        FakeResponse(404): ToolError,
        FakeResponse(403, headers={"X-RateLimit-Remaining": "0"}): ToolError,
    }
    for response, expected in cases.items():
        tb = toolbox_with({"/repos/o/r": response})
        with pytest.raises(expected) as info:
            tb.call("repo_overview", {"repo_url": url})
        assert type(info.value) is expected


def test_toolbox_validates_arguments():
    tb = toolbox_with({})
    for name, args in [("nope", {}), ("read_file", {"repo_url": "x"}),
                       ("read_file", {"repo_url": "x", "path": "a", "bogus": 1})]:
        with pytest.raises(ToolError):
            tb.call(name, args)


def test_fault_injection_modes():
    class Inner:
        def schemas(self): return []
        def describe(self): return ""
        def call(self, name, args): return "real"

    t = FaultInjectingToolbox(Inner(), "transient")
    with pytest.raises(TransientToolError):
        t.call("read_file", {})
    assert t.call("read_file", {}) == "real" and t.call("other", {}) == "real"
    p = FaultInjectingToolbox(Inner(), "persistent")
    for _ in range(3):
        with pytest.raises(ToolError):
            p.call("read_file", {})


def test_validate_report_catches_problems():
    assert validate_report("nope")
    problems = validate_report({"summary": "s", "repository": "r", "files_reviewed": [], "actions_taken": [],
                                "assumptions_and_limitations": [],
                                "issues": [{"file": "a", "severity": "urgent", "category": "c",
                                            "description": "d", "suggested_fix": "f", "line": "3"}]})
    assert any("severity" in p for p in problems) and any("line" in p for p in problems)
    assert any("actions_taken" in p for p in problems)
