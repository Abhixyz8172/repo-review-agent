from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .agent import Agent
from .config import load_settings
from .errors import ConfigError
from .faults import MODES, FaultInjectingToolbox
from .llm import OpenAICompatLLM
from .report import render_markdown
from .tools import Toolbox
from .trace import Tracer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="repo_agent",
        description="Autonomous agent that reviews a public GitHub repository for code-quality issues.")
    p.add_argument("goal", help='e.g. "Review https://github.com/pallets/click and suggest fixes"')
    p.add_argument("--inject-failure", choices=MODES, help="break the read_file tool on purpose")
    p.add_argument("--inject-tool", default="read_file", help="tool to break (default: read_file)")
    p.add_argument("--max-steps", type=int, help="override the step budget (default 25)")
    p.add_argument("--model", help="override LLM_MODEL")
    p.add_argument("--out-dir", help="where to write trace/report (default runs/<timestamp>)")
    p.add_argument("--quiet", action="store_true", help="do not echo the trace to the terminal")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings().with_overrides(max_steps=args.max_steps, model=args.model)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    out_dir = args.out_dir or os.path.join("runs", time.strftime("%Y%m%d-%H%M%S"))
    tracer = Tracer(out_dir=out_dir, echo=not args.quiet)
    toolbox = Toolbox(settings)
    if args.inject_failure:
        toolbox = FaultInjectingToolbox(toolbox, args.inject_failure, args.inject_tool)
        tracer.emit("error", message=f"fault injection active: {args.inject_failure} on {args.inject_tool}")

    agent = Agent(OpenAICompatLLM(settings), toolbox, settings, tracer)
    result = agent.run(args.goal)

    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump({"status": result.status, "plan": result.plan, "report": result.report,
                   "stats": result.stats}, fh, indent=2)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(render_markdown(result.report, result.stats, result.plan, result.status))
    tracer.close()
    print(f"\nStatus: {result.status} | stats: {result.stats}\nOutputs written to {out_dir}/")
    return 0 if result.status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
