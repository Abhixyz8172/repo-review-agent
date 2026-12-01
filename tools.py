"""Tools the agent can call. Every tool returns JSON-serialisable data or raises ToolError."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Callable

import requests

from .config import Settings
from .errors import ToolError, TransientToolError

GITHUB_API = "https://api.github.com"
_REPO_RE = re.compile(r"github\.com[/:]([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?:[/#?]|$)")


def parse_repo_url(url: str) -> tuple[str, str]:
    match = _REPO_RE.search(url or "")
    if not match:
        raise ToolError(f"Not a recognisable GitHub repository URL: {url!r}. "
                        "Expected https://github.com/<owner>/<repo>.")
    return match.group(1), match.group(2)


# --------------------------------------------------------------------------- GitHub client
class GitHubClient:
    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self.settings = settings
        self.session = session or requests.Session()
        self._repo_cache: dict[tuple[str, str], dict] = {}
        self._file_cache: dict[tuple[str, str, str], str] = {}

    def _request(self, path: str, params: dict | None = None, raw: bool = False):
        headers = {
            "Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json",
            "User-Agent": "repo-review-agent",
        }
        if self.settings.github_token:
            headers["Authorization"] = f"Bearer {self.settings.github_token}"
        try:
            resp = self.session.get(GITHUB_API + path, params=params, headers=headers,
                                    timeout=self.settings.request_timeout)
        except requests.Timeout as exc:
            raise TransientToolError("GitHub request timed out") from exc
        except requests.ConnectionError as exc:
            raise TransientToolError(f"Network error talking to GitHub: {exc}") from exc

        if resp.status_code == 200:
            return resp.text if raw else resp.json()
        if resp.status_code == 404:
            raise ToolError(f"Not found (404): {path}. Check the repository URL or file path; "
                            "use list_files to see valid paths.")
        if resp.status_code in (403, 429):
            if resp.headers.get("X-RateLimit-Remaining") == "0":
                raise ToolError("GitHub API rate limit exhausted (60 req/hour unauthenticated). "
                                "Do not retry; finish with the evidence already gathered and note "
                                "this limitation. (Set GITHUB_TOKEN to raise the limit.)")
            raise TransientToolError(f"GitHub returned {resp.status_code}")
        if resp.status_code >= 500:
            raise TransientToolError(f"GitHub returned {resp.status_code}")
        raise ToolError(f"GitHub API error {resp.status_code}: {resp.text[:200]}")

    def repo_info(self, owner: str, repo: str) -> dict:
        key = (owner, repo)
        if key not in self._repo_cache:
            self._repo_cache[key] = self._request(f"/repos/{owner}/{repo}")
        return self._repo_cache[key]

    def languages(self, owner: str, repo: str) -> dict:
        return self._request(f"/repos/{owner}/{repo}/languages")

    def tree(self, owner: str, repo: str) -> dict:
        branch = self.repo_info(owner, repo).get("default_branch", "main")
        return self._request(f"/repos/{owner}/{repo}/git/trees/{branch}", params={"recursive": "1"})

    def file_text(self, owner: str, repo: str, path: str) -> str:
        key = (owner, repo, path)
        if key not in self._file_cache:
            text = self._request(f"/repos/{owner}/{repo}/contents/{path.lstrip('/')}", raw=True)
            if "\x00" in text:
                raise ToolError(f"{path} looks like a binary file; choose a text/source file.")
            self._file_cache[key] = text
        return self._file_cache[key]


# --------------------------------------------------------------------------- static analysis
_NEST = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)
_BRANCH = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp,
           ast.BoolOp, ast.comprehension, ast.Assert)


def _max_depth(node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(node):
        best = max(best, _max_depth(child, depth + 1 if isinstance(child, _NEST) else depth))
    return best


def analyze_source(source: str, top_n: int = 8) -> dict[str, Any]:
    """Objective metrics and smells for one Python file (no judgement; the LLM interprets)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"syntax_error": {"line": exc.lineno, "message": exc.msg}}

    functions, smells = [], []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = node.end_lineno or node.lineno
            complexity = 1 + sum(isinstance(n, _BRANCH) for n in ast.walk(node))
            functions.append({
                "name": node.name, "line": node.lineno, "length": end - node.lineno + 1,
                "cyclomatic_approx": complexity, "max_nesting": _max_depth(node),
                "params": len(node.args.args) + len(node.args.kwonlyargs),
                "has_docstring": ast.get_docstring(node) is not None,
            })
            for default in node.args.defaults + node.args.kw_defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    smells.append({"line": default.lineno, "kind": "mutable_default_argument",
                                   "detail": f"in {node.name}()"})
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            smells.append({"line": node.lineno, "kind": "bare_except", "detail": ""})
        elif isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            smells.append({"line": node.lineno, "kind": "wildcard_import", "detail": node.module or ""})
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in {"eval", "exec"}):
            smells.append({"line": node.lineno, "kind": f"{node.func.id}_call", "detail": ""})

    todo_lines = [i for i, line in enumerate(source.splitlines(), 1)
                  if re.search(r"\b(TODO|FIXME|HACK|XXX)\b", line)]
    functions.sort(key=lambda f: (f["cyclomatic_approx"], f["length"]), reverse=True)
    return {
        "total_lines": len(source.splitlines()),
        "function_count": len(functions),
        "class_count": sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree)),
        "functions_without_docstring": sum(not f["has_docstring"] for f in functions),
        "most_complex_functions": functions[:top_n],
        "smells": sorted(smells, key=lambda s: s["line"])[:25],
        "todo_comment_lines": todo_lines[:15],
    }


# --------------------------------------------------------------------------- toolbox
@dataclass
class ToolSpec:
    name: str
    description: str
    properties: dict[str, dict]
    required: list[str]
    fn: Callable[..., Any]

    def schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.properties,
                           "required": self.required, "additionalProperties": False}}}


class Toolbox:
    def __init__(self, settings: Settings, github: GitHubClient | None = None):
        self.github = github or GitHubClient(settings)
        repo = {"repo_url": {"type": "string", "description": "https://github.com/<owner>/<repo>"}}
        self._tools = {t.name: t for t in [
            ToolSpec("repo_overview",
                     "Fetch repository metadata: description, languages, size, stars, license, "
                     "default branch, last push, open issues.",
                     repo, ["repo_url"], self.repo_overview),
            ToolSpec("list_files",
                     "List files in the repository (default branch). Filter by extension and/or "
                     "path prefix; sorted largest-first by default. Use this to choose what to review.",
                     {**repo,
                      "extension": {"type": "string", "description": "e.g. '.py'. Empty for all files."},
                      "path_prefix": {"type": "string", "description": "Only paths starting with this."},
                      "sort_by": {"type": "string", "enum": ["size", "path"]},
                      "max_files": {"type": "integer", "description": "Default 40, max 150."}},
                     ["repo_url"], self.list_files),
            ToolSpec("read_file",
                     "Read a source file with line numbers so you can cite exact lines. "
                     "Long files are truncated; use start_line to page further.",
                     {**repo, "path": {"type": "string"},
                      "start_line": {"type": "integer", "description": "1-based. Default 1."},
                      "max_chars": {"type": "integer", "description": "Default 6000, max 12000."}},
                     ["repo_url", "path"], self.read_file),
            ToolSpec("analyze_python_file",
                     "Run static analysis (AST based) on a Python file in the repo: function length, "
                     "complexity, nesting, docstring coverage, bare excepts, mutable defaults, "
                     "wildcard imports, eval/exec, TODO comments. Returns objective metrics only.",
                     {**repo, "path": {"type": "string"}},
                     ["repo_url", "path"], self.analyze_python_file),
        ]}

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def describe(self) -> str:
        return "\n".join(f"- {t.name}: {t.description}" for t in self._tools.values())

    def call(self, name: str, args: dict) -> Any:
        spec = self._tools.get(name)
        if spec is None:
            raise ToolError(f"Unknown tool {name!r}. Available tools: {', '.join(self._tools)}.")
        missing = [k for k in spec.required if k not in args]
        if missing:
            raise ToolError(f"Missing required argument(s) for {name}: {', '.join(missing)}.")
        unexpected = [k for k in args if k not in spec.properties]
        if unexpected:
            raise ToolError(f"Unexpected argument(s) for {name}: {', '.join(unexpected)}. "
                            f"Allowed: {', '.join(spec.properties)}.")
        try:
            return spec.fn(**args)
        except TypeError as exc:
            raise ToolError(f"Bad arguments for {name}: {exc}") from exc

    # ---- tool implementations
    def repo_overview(self, repo_url: str) -> dict:
        owner, repo = parse_repo_url(repo_url)
        info = self.github.repo_info(owner, repo)
        return {
            "full_name": info.get("full_name"), "description": info.get("description"),
            "default_branch": info.get("default_branch"), "stars": info.get("stargazers_count"),
            "open_issues": info.get("open_issues_count"), "size_kb": info.get("size"),
            "license": (info.get("license") or {}).get("spdx_id"), "pushed_at": info.get("pushed_at"),
            "archived": info.get("archived"), "languages_bytes": self.github.languages(owner, repo),
        }

    def list_files(self, repo_url: str, extension: str = "", path_prefix: str = "",
                   sort_by: str = "size", max_files: int = 40) -> dict:
        owner, repo = parse_repo_url(repo_url)
        max_files = max(1, min(int(max_files), 150))
        tree = self.github.tree(owner, repo)
        files = [e for e in tree.get("tree", []) if e.get("type") == "blob"
                 and e["path"].lower().endswith(extension.lower())
                 and e["path"].startswith(path_prefix)]
        files.sort(key=(lambda e: -e.get("size", 0)) if sort_by == "size" else (lambda e: e["path"]))
        return {"total_matching": len(files), "returned": min(len(files), max_files),
                "tree_truncated_by_github": bool(tree.get("truncated")),
                "files": [{"path": e["path"], "size_bytes": e.get("size", 0)} for e in files[:max_files]]}

    def read_file(self, repo_url: str, path: str, start_line: int = 1, max_chars: int = 6000) -> dict:
        owner, repo = parse_repo_url(repo_url)
        max_chars = max(500, min(int(max_chars), 12000))
        lines = self.github.file_text(owner, repo, path).splitlines()
        start = max(1, int(start_line))
        out, used = [], 0
        for number in range(start, len(lines) + 1):
            row = f"{number}: {lines[number - 1]}"
            if used + len(row) > max_chars and out:
                break
            out.append(row)
            used += len(row) + 1
        last = start + len(out) - 1
        return {"path": path, "total_lines": len(lines), "shown_lines": f"{start}-{last}",
                "truncated": last < len(lines), "content": "\n".join(out)}

    def analyze_python_file(self, repo_url: str, path: str) -> dict:
        if not path.endswith(".py"):
            raise ToolError("analyze_python_file only supports .py files; use read_file for others.")
        owner, repo = parse_repo_url(repo_url)
        result = analyze_source(self.github.file_text(owner, repo, path))
        result["path"] = path
        return result
