import pytest

from conftest import FakeLLM, FakeToolbox, call, good_report, plan_turn
from repo_agent.agent import Agent, parse_plan
from repo_agent.errors import ToolError, TransientToolError
from repo_agent.llm import AssistantTurn

LIST = {"list_files": lambda a: {"files": [{"path": "a.py", "size_bytes": 10}]}}


def make(settings, no_sleep, turns, handlers=None):
    delays, sleep = no_sleep
    llm, tb = FakeLLM(turns), FakeToolbox(handlers or LIST)
    return Agent(llm, tb, settings, sleep=sleep), llm, tb, delays


def test_happy_path(settings, no_sleep):
    agent, llm, tb, _ = make(settings, no_sleep, [
        plan_turn(), call("list_files", {"repo_url": "x"}), call("submit_report", good_report(), "c2")])
    result = agent.run("review x")
    assert result.status == "complete"
    assert result.report["issues"][0]["file"] == "a.py"
    assert result.plan["steps"][0]["description"] == "list files"
    assert tb.log == [("list_files", {"repo_url": "x"})]


def test_plan_is_requested_before_any_tool_runs(settings, no_sleep):
    agent, llm, tb, _ = make(settings, no_sleep, [plan_turn(), call("submit_report", good_report())])
    agent.run("goal")
    assert llm.calls[0]["tools"] is None  # planner call has no tools
    assert tb.log == []


def test_fenced_plan_json_is_parsed():
    plan = parse_plan('Sure!\n```json\n{"steps":[{"id":1,"description":"do it"}]}\n```')
    assert plan["steps"][0]["description"] == "do it"


def test_bad_plan_is_retried_then_accepted(settings, no_sleep):
    agent, llm, _, _ = make(settings, no_sleep, [
        plan_turn("no json here"), plan_turn(), call("submit_report", good_report())])
    assert agent.run("goal").status == "complete"
    assert "Invalid plan" in llm.calls[1]["messages"][-1]["content"]


def test_malformed_tool_arguments_are_reported_back_and_recovered(settings, no_sleep):
    agent, llm, tb, _ = make(settings, no_sleep, [
        plan_turn(), call("list_files", None, raw="{bad json"), call("list_files", {"repo_url": "x"}, "c2"),
        call("submit_report", good_report(), "c3")])
    result = agent.run("goal")
    assert result.status == "complete"
    assert result.stats["tool_failures"] == 1
    assert len(tb.log) == 1  # the malformed call never reached the tool


def test_transient_error_is_retried_with_backoff(settings, no_sleep):
    state = {"n": 0}

    def flaky(a):
        state["n"] += 1
        if state["n"] < 3:
            raise TransientToolError("timeout")
        return {"files": []}

    agent, _, tb, delays = make(settings, no_sleep, [
        plan_turn(), call("list_files", {"repo_url": "x"}), call("submit_report", good_report(), "c2")],
        {"list_files": flaky})
    result = agent.run("goal")
    assert result.status == "complete"
    assert result.stats["retries"] == 2 and delays == [0.5, 1.0]
    assert result.stats["tool_failures"] == 0


def test_transient_error_that_never_clears_surfaces_to_the_model(settings, no_sleep):
    def dead(a):
        raise TransientToolError("timeout")

    agent, llm, _, _ = make(settings, no_sleep, [
        plan_turn(), call("list_files", {"repo_url": "x"}), call("submit_report", good_report(), "c2")],
        {"list_files": dead})
    result = agent.run("goal")
    assert result.stats["tool_failures"] == 1
    tool_msg = [m for m in llm.calls[-1]["messages"] if m["role"] == "tool"][0]
    assert "still failing after 3 attempts" in tool_msg["content"]


def test_invalid_report_is_rejected_then_fixed(settings, no_sleep):
    bad = good_report(summary="")
    agent, llm, _, _ = make(settings, no_sleep, [
        plan_turn(), call("submit_report", bad), call("submit_report", good_report(), "c2")])
    result = agent.run("goal")
    assert result.status == "complete" and result.stats["tool_failures"] == 1
    rejection = [m for m in llm.calls[-1]["messages"] if m["role"] == "tool"][0]["content"]
    assert "'summary' must be a non-empty string" in rejection


def test_model_can_replan(settings, no_sleep):
    agent, _, _, _ = make(settings, no_sleep, [
        plan_turn(), call("update_plan", {"reason": "tool broke", "steps": ["try other file", "report"]}),
        call("submit_report", good_report(), "c2")])
    result = agent.run("goal")
    assert result.stats["replans"] == 1
    assert result.plan["steps"][0]["description"] == "try other file"


def test_persistent_tool_failure_still_yields_an_honest_report(settings, no_sleep):
    def broken(a):
        raise ToolError("service unavailable")

    limited = good_report(issues=[], assumptions_and_limitations=["list_files was unavailable"])
    agent, _, _, _ = make(settings, no_sleep, [
        plan_turn(), call("list_files", {"repo_url": "x"}), call("list_files", {"repo_url": "x"}, "c2"),
        call("submit_report", limited, "c3")], {"list_files": broken})
    result = agent.run("goal")
    assert result.status == "complete" and result.stats["tool_failures"] == 2
    assert "unavailable" in result.report["assumptions_and_limitations"][0]


def test_step_budget_exhaustion_forces_a_partial_report(settings, no_sleep):
    loop = [call("list_files", {"repo_url": "x"}, f"c{i}") for i in range(settings.max_steps)]
    agent, llm, _, _ = make(settings, no_sleep, [plan_turn(), *loop, call("submit_report", good_report(), "f")])
    result = agent.run("goal")
    assert result.status == "partial"
    assert llm.calls[-1]["tool_choice"]["function"]["name"] == "submit_report"
    assert any("Only 3 steps remain" in str(m["content"]) for m in llm.calls[-1]["messages"])


def test_model_that_never_calls_tools_ends_with_a_mechanical_fallback_report(settings, no_sleep):
    talk = AssistantTurn(content="I think it is fine.")
    agent, _, _, _ = make(settings, no_sleep, [plan_turn(), talk, talk, talk, talk, talk, talk])
    result = agent.run("goal")
    assert result.status == "failed"
    assert result.report["issues"] == []
    assert "no findings were made" in result.report["summary"]


def test_llm_outage_returns_failed_status_instead_of_crashing(settings, no_sleep):
    from repo_agent.errors import LLMUnavailable

    class Down:
        def chat(self, *a, **k):
            raise LLMUnavailable("provider down")

    agent = Agent(Down(), FakeToolbox(LIST), settings)
    result = agent.run("goal")
    assert result.status == "failed" and "provider down" in result.report["assumptions_and_limitations"][0]
