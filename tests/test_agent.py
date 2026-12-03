"""Offline tests: a scripted fake LLM drives the real graph and real tools."""
from autonomous_agent.config import Settings
from autonomous_agent.main import build_agent


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)

    def json(self, system, user, attempts=3):
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def text(self, system, user, **kwargs):
        return self.script.pop(0)


def make(tmp_path, script, max_steps=5):
    settings = Settings(workspace=str(tmp_path), max_steps=max_steps)
    return build_agent(settings, llm=FakeLLM(script), on_event=lambda _m: None)


PLAN = {"reasoning": "r", "plan": [{"step": "write hello.txt", "status": "pending"}]}
WRITE = {"thought": "write it", "tool": "write_file", "args": {"path": "hello.txt", "content": "hi"}}
DONE = {"assessment": "file written", "plan_updates": [{"id": 1, "status": "done"}], "decision": "done", "reason": "ok"}


def test_happy_path(tmp_path):
    agent = make(tmp_path, [PLAN, WRITE, DONE, "## Outcome\nachieved\nLESSON: verify files"])
    final = agent.run("create hello.txt")
    assert final["status"] == "done"
    assert (tmp_path / "hello.txt").read_text() == "hi"
    assert (tmp_path / "REPORT.md").exists()
    assert agent.memory.recent() == ["verify files"]


def test_replan_after_bad_tool(tmp_path):
    bad = {"thought": "oops", "tool": "nonexistent", "args": {}}
    replan = {"assessment": "tool does not exist", "plan_updates": [], "decision": "replan", "reason": "x"}
    agent = make(tmp_path, [PLAN, bad, replan, PLAN, WRITE, DONE, "## Outcome\nok"])
    final = agent.run("create hello.txt")
    assert final["status"] == "done"
    assert final["history"][0]["observation"].startswith("ERROR: unknown tool")


def test_budget_exhaustion(tmp_path):
    cont = {"assessment": "partial", "plan_updates": [], "decision": "continue", "reason": "x"}
    agent = make(tmp_path, [PLAN, WRITE, cont, "## Outcome\npartial"], max_steps=1)
    assert agent.run("goal")["status"] == "budget"


def test_sandbox_blocks_escape_and_runs_code(tmp_path):
    agent = make(tmp_path, [])
    tools = agent.tools
    assert tools.call("read_file", {"path": "../../etc/passwd"}).startswith("ERROR")
    assert tools.call("write_file", {"path": "/tmp/x.txt", "content": "x"}).startswith("ERROR")
    out = tools.call("run_python", {"code": "print(6*7)"})
    assert "exit_code=0" in out and "42" in out
    assert "ERROR" in tools.call("fetch_url", {"url": "http://127.0.0.1:8000"})


def test_check_model_fails_fast_with_help():
    import pytest
    from types import SimpleNamespace
    from autonomous_agent.llm import LLM, FatalLLMError

    llm = LLM(Settings(api_key="k", model="old-retired-model"))
    llm.client = SimpleNamespace(models=SimpleNamespace(list=lambda: SimpleNamespace(
        data=[SimpleNamespace(id="openai/gpt-oss-120b")])))
    with pytest.raises(FatalLLMError) as err:
        llm.check_model()
    assert "openai/gpt-oss-120b" in str(err.value)


def test_split_lesson_handles_markdown_and_dangling_markers():
    from autonomous_agent.graph import split_lesson

    report, lesson = split_lesson("## Outcome\nok\n\n---\n\n**LESSON:** read sources first")
    assert report == "## Outcome\nok" and lesson == "read sources first"
    assert split_lesson("no lesson here") == ("no lesson here", "")


def test_facts_are_kept_in_scratchpad(tmp_path):
    done = dict(DONE, facts=["Milvus: Apache-2.0 (source: github.com/milvus-io/milvus)"])
    agent = make(tmp_path, [PLAN, WRITE, done, "## Outcome\nok"])
    final = agent.run("goal")
    assert final["notes"] == ["Milvus: Apache-2.0 (source: github.com/milvus-io/milvus)"]


def test_model_error_does_not_burn_budget_and_recovers(tmp_path):
    from autonomous_agent.llm import LLMError

    agent = make(tmp_path, [PLAN, LLMError("boom"), WRITE, DONE, "## Outcome\nok"], max_steps=2)
    final = agent.run("goal")
    assert final["status"] == "done" and final["iteration"] == 1
    assert final["history"][0]["tool"] == "(none)"


def test_three_model_errors_in_a_row_stop_the_run(tmp_path):
    import pytest
    from autonomous_agent.llm import FatalLLMError, LLMError

    err = LLMError("boom")
    agent = make(tmp_path, [PLAN, err, err, err])
    with pytest.raises(FatalLLMError):
        agent.run("goal")


def test_daily_quota_is_fatal_and_json_retries_transient_errors(monkeypatch):
    import httpx
    import openai
    import pytest
    from types import SimpleNamespace
    from autonomous_agent import llm as llm_mod
    from autonomous_agent.llm import LLM, FatalLLMError, LLMError

    monkeypatch.setattr(llm_mod.time, "sleep", lambda _s: None)
    model = LLM(Settings(api_key="k", model="openai/gpt-oss-120b"))

    resp = httpx.Response(429, request=httpx.Request("POST", "http://x"))
    def quota(**_kw):
        raise openai.RateLimitError("Rate limit reached ... on tokens per day (TPD): Limit 200000", response=resp, body=None)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=quota)))
    with pytest.raises(FatalLLMError):
        model.text("s", "u")

    calls = {"n": 0}
    def flaky(system, user, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise LLMError("transient")
        return '{"ok": true}'
    model.text = flaky
    assert model.json("s", "u") == {"ok": True}
