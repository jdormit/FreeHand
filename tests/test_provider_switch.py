"""Moving a session between APIs and services: reasoning is set aside where it was written and put back on return."""
from __future__ import annotations

import json

from fakes import load_runtime, make_session, transcript
from freehand import session
from freehand.runtime import providers
import test_connections as conns
import test_workbench as wb

client = wb.client


def responses_turns():
    return [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-1"},
        {"type": "function_call", "id": "fc_1", "call_id": "call|1", "name": "bash",
         "arguments": '{"command": "ls"}'},
        {"type": "function_call_output", "call_id": "call|1", "output": "a"},
        {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": "enc-2"},
        {"type": "function_call", "call_id": "call_2", "name": "bash", "arguments": '{"command": "ls"}'},
        {"type": "function_call_output", "call_id": "call_2", "output": "a"},
        {"type": "reasoning", "id": "rs_3", "summary": [], "encrypted_content": "enc-3"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]},
    ]


def test_responses_reasoning_survives_a_round_trip_through_messages():
    items = responses_turns()
    stripped, entries = providers.split_reasoning(items, providers.RESPONSES)
    assert [e["data"][0]["encrypted_content"] for e in entries] == ["enc-1", "enc-2", "enc-3"]
    assert not any(i.get("type") == "reasoning" for i in stripped) and len(items) == 9    # input unchanged
    claude = providers.convert(stripped, providers.RESPONSES, providers.ANTHROPIC)
    back = providers.convert(claude, providers.ANTHROPIC, providers.RESPONSES)
    # the tool ID was rewritten for Anthropic, so the reasoning finds its place by the call it came before
    assert back[1]["call_id"] != "call|1"
    restored, n = providers.restore_reasoning(back, providers.RESPONSES, json.loads(json.dumps(entries)))
    assert n == 3
    kinds = [(i.get("type"), i.get("encrypted_content")) for i in restored]
    assert kinds[1] == ("reasoning", "enc-1") and kinds[2][0] == "function_call"
    assert kinds[4] == ("reasoning", "enc-2") and kinds[5][0] == "function_call"    # the same call twice, in order
    assert kinds[7] == ("reasoning", "enc-3") and restored[8]["role"] == "assistant"


def test_reasoning_for_a_turn_that_is_gone_is_dropped():
    stripped, entries = providers.split_reasoning(responses_turns(), providers.RESPONSES)
    edited = [i for i in stripped if i.get("role") != "assistant"]        # the final answer was edited away
    restored, n = providers.restore_reasoning(edited, providers.RESPONSES, entries)
    assert n == 2 and [i["encrypted_content"] for i in restored if i.get("type") == "reasoning"] == ["enc-1", "enc-2"]


def test_thinking_blocks_survive_a_round_trip_through_responses_and_chat():
    items = [{"role": "user", "content": "go"},
             {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "sig"},
                                               {"type": "text", "text": "Looking."},
                                               {"type": "tool_use", "id": "t1", "name": "bash",
                                                "input": {"command": "ls"}}]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a"}]},
             {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "xx"},
                                               {"type": "text", "text": "done"}]}]
    stripped, entries = providers.split_reasoning(items, providers.ANTHROPIC)
    assert len(entries) == 2 and items[1]["content"][0]["type"] == "thinking"
    for other in (providers.RESPONSES, providers.CHAT):
        there = providers.convert(stripped, providers.ANTHROPIC, other)
        back = providers.convert(there, other, providers.ANTHROPIC)
        restored, n = providers.restore_reasoning(back, providers.ANTHROPIC, entries)
        assert n == 2
        assert [b["type"] for b in restored[1]["content"]] == ["thinking", "text", "tool_use"]
        assert [b["type"] for b in restored[3]["content"]] == ["redacted_thinking", "text"]


def test_chat_reasoning_fields_survive_a_round_trip():
    items = [{"role": "user", "content": "go"},
             {"role": "assistant", "content": "", "reasoning_content": "think",
              "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash",
                                                                          "arguments": '{"command":"ls"}'}}]},
             {"role": "tool", "tool_call_id": "c1", "content": "a"},
             {"role": "assistant", "content": "done", "reasoning_details": [{"type": "x"}]}]
    stripped, entries = providers.split_reasoning(items, providers.CHAT)
    assert not any(k in m for m in stripped for k in providers.CHAT_REASONING)
    back = providers.convert(providers.convert(stripped, providers.CHAT, providers.ANTHROPIC),
                             providers.ANTHROPIC, providers.CHAT)
    restored, n = providers.restore_reasoning(back, providers.CHAT, entries)
    assert n == 2 and restored[1]["reasoning_content"] == "think"
    assert restored[3]["reasoning_details"] == [{"type": "x"}]


def agent_on(tmp_path, items, **cfg):
    h = make_session(tmp_path, "http://127.0.0.1:9/v1", **cfg)
    (h / "transcript.json").write_text(json.dumps({"items": items}))
    agent = load_runtime(h).Agent(h)
    agent.start()
    return h, agent


def test_switching_away_and_back_puts_the_reasoning_back(tmp_path):
    h, agent = agent_on(tmp_path, responses_turns(), model="gpt-a")
    agent.switch_api("claude-x", "anthropic", api_base="http://127.0.0.1:9", api_key_env="K")
    assert agent.provider.name == "anthropic" and agent.cfg["api_base"] == "http://127.0.0.1:9"
    assert "thinking" not in json.dumps(transcript(h)) and "enc-1" not in json.dumps(transcript(h))
    stash = json.loads((h / ".state" / "reasoning.json").read_text())["origins"]
    assert len(stash) == 1 and len(next(iter(stash.values()))) == 3
    assert "earlier reasoning could not be carried over" in agent.notes[-1]
    agent.switch_api("gpt-a", "openai-responses", api_base="http://127.0.0.1:9/v1", api_key_env=None)
    got = [i.get("encrypted_content") for i in agent.items if i.get("type") == "reasoning"]
    assert got == ["enc-1", "enc-2", "enc-3"] and "put back" in agent.notes[-1]
    assert json.loads((h / ".state" / "reasoning.json").read_text())["origins"] == {}
    journal = [json.loads(line) for line in (h / "log" / "journal.jsonl").read_text().splitlines()]
    switches = [e for e in journal if e["kind"] == "api_switch"]
    assert [e["reasoning_restored"] for e in switches] == [0, 3]


def test_reasoning_goes_back_only_to_the_model_that_wrote_it(tmp_path):
    h, agent = agent_on(tmp_path, responses_turns(), model="gpt-a")
    agent.switch_api("claude-x", "anthropic", api_base="http://127.0.0.1:9", api_key_env="K")
    agent.switch_api("gpt-b", "openai-responses", api_base="http://127.0.0.1:9/v1", api_key_env=None)
    assert not any(i.get("type") == "reasoning" for i in agent.items)
    assert "could not be carried over" in agent.notes[-1] and "put back" not in agent.notes[-1]


def test_a_service_switch_within_one_api_sets_reasoning_aside_without_converting(tmp_path):
    items = [{"role": "user", "content": "go"},
             {"role": "assistant", "content": "hi", "reasoning_content": "think"}]
    h, agent = agent_on(tmp_path, items, provider="openai-chat", model="m")
    agent.switch_api("m", "openai-chat", api_base="http://127.0.0.1:8/v1", api_key_env="OTHER", request_extra=None)
    assert agent.items == [{"role": "user", "content": "go"}, {"role": "assistant", "content": "hi"}]
    assert agent.cfg["api_base"] == "http://127.0.0.1:8/v1" and agent.cfg["api_key_env"] == "OTHER"
    assert "another service; the model is still m" in agent.notes[-1]
    agent.switch_api("m", "openai-chat", api_base="http://127.0.0.1:9/v1", api_key_env=None)
    assert agent.items[1]["reasoning_content"] == "think"


# ---- the terminal's /model across saved connections ----------------------------------------------------------- #
def two_connections(gpt_url, claude_url):
    a = {"provider": "openai-responses", "api_base": gpt_url + "/v1", "api_key_env": "GPT_KEY", "auth": "api_key",
         "model": "gpt-6-astra"}
    b = {"provider": "anthropic", "api_base": claude_url, "api_key_env": "CLAUDE_KEY", "auth": "api_key",
         "model": "claude-opus-5-5"}
    session.write_settings({**a, "active_connection": "a", "connections": {
        "a": {"name": "GPT", "config": a, "models": ["gpt-6-astra"]},
        "b": {"name": "Claude direct", "config": b, "models": ["claude-opus-5-5"]}}})


def test_model_moves_a_terminal_session_to_another_connection_and_back(tmp_path, monkeypatch):
    from fake_providers import FakeAnthropic, text
    from fakes import FakeResponses, call, say
    from repl_driver import Driver, wait_until
    monkeypatch.setenv("GPT_KEY", "g")
    monkeypatch.setenv("CLAUDE_KEY", "c")
    gpt = FakeResponses([[call("bash", 1, command="echo hi")], [say("GPT here.")], [say("GPT again.")]])
    claude = FakeAnthropic([[text("Claude here.")]])
    try:
        two_connections(gpt.url, claude.url)
        d = session.create(tmp_path, interactive=True)
        drv = Driver(d, tmp_path)
        drv.turn("run something")
        drv.send("/model claude-opus-5-5\r")            # only the other connection lists it
        wait_until(lambda: "Model: claude-opus-5-5" in drv.out, what="the switch")
        assert "This session now uses Claude direct" in drv.out
        drv.turn("your turn, Claude")
        drv.send("/model gpt-6-astra\r")
        wait_until(lambda: "Model: gpt-6-astra" in drv.out, what="the switch back")
        drv.turn("and GPT again")
        drv.quit()
    finally:
        gpt.close()
        claude.close()
    assert len(claude.requests) == 1 and claude.headers[0]["x-api-key"] == "c"
    sent = json.dumps(claude.requests[0]["messages"])
    assert "converted to the Anthropic Messages API format" in sent and "enc0" not in sent
    back = gpt.requests[-1]["input"]
    # the reasoning GPT wrote before the switch went back to it, before the call and the answer it came with
    assert [i["encrypted_content"] for i in back if i.get("type") == "reasoning"] == ["enc0", "enc1"]
    assert "Claude here." in json.dumps(back) and "was put back" in json.dumps(back)
    cfg = json.loads((d / "config.json").read_text())
    assert (cfg["connection_id"], cfg["provider"], cfg["api_key_env"]) == ("a", "openai-responses", "GPT_KEY")
    settings = session.load_settings()                 # neither connection's default changed
    assert settings["model"] == "gpt-6-astra"
    assert settings["connections"]["b"]["config"]["model"] == "claude-opus-5-5"


# ---- the browser's picker: a conversation moves to another connection --------------------------------------- #
def test_a_connection_picked_while_a_turn_runs_applies_when_it_ends(client):
    a = conns.add(client, "A", {"provider": "anthropic", "api_base": "https://a.example/v1", "model": "claude-x"},
                  default=True)
    b = conns.add(client, "B", {"provider": "openai-chat", "api_base": "https://b.example/v1", "model": "ds",
                                "auth": "none"})
    c = client.hub.controller(wb.create(client))
    c.busy = True
    c.configure("model", "ds", b)
    assert c.pending == {"model": "ds", "connection": b} and c.agent.cfg["connection_id"] == a
    c.busy = False
    assert c.apply_pending() is None
    assert (c.agent.cfg["connection_id"], c.agent.cfg["provider"], c.agent.cfg["api_base"]) == (
        b, "openai-chat", "https://b.example/v1")
    assert c.state()["connection_id"] == b and session.load_settings()["active_connection"] == a


# ---- resuming with --provider moves the session instead of ignoring the flag ---------------------------------- #
def test_resuming_with_another_provider_converts_and_coming_back_restores(tmp_path, monkeypatch, capsys):
    from fake_providers import FakeAnthropic, text
    from fakes import FakeResponses, call, say
    from freehand import cli
    monkeypatch.setenv("CLAUDE_KEY", "c")
    gpt = FakeResponses([[call("bash", 1, command="echo hi")], [say("GPT here.")], [say("GPT again.")]])
    claude = FakeAnthropic([[text("Claude here.")]])
    try:
        session.save_setting("api_base", gpt.url)
        monkeypatch.chdir(tmp_path)
        assert cli.main(["-p", "run something", "--model", "gpt-a"]) == 0
        assert cli.main(["-c", "-p", "your turn", "--provider", "anthropic", "--api-base", claude.url,
                         "--api-key-env", "CLAUDE_KEY", "--model", "claude-opus-5-5"]) == 0
        d = session.for_cwd(tmp_path, interactive_only=False)[0]["path"]
        cfg = json.loads((d / "config.json").read_text())
        assert (cfg["provider"], cfg["api_base"], cfg["model"]) == ("anthropic", claude.url, "claude-opus-5-5")
        assert cli.main(["-c", "-p", "and back", "--provider", "openai-responses", "--api-base", gpt.url,
                         "--model", "gpt-a"]) == 0
    finally:
        gpt.close()
        claude.close()
    assert "Ignored for a resumed session" not in capsys.readouterr().err
    sent = json.dumps(claude.requests[0]["messages"])
    assert "converted to the Anthropic Messages API format" in sent and "enc0" not in sent
    back = gpt.requests[-1]["input"]
    assert [i["encrypted_content"] for i in back if i.get("type") == "reasoning"] == ["enc0", "enc1"]
    assert gpt.requests[-1]["model"] == "gpt-a" and "Claude here." in json.dumps(back)
    assert session.load_settings().get("provider") in (None, "openai-responses")       # defaults untouched


def test_freehand_models_lists_every_saved_connection(monkeypatch, capsys):
    from freehand import cli
    from freehand.runtime import auth
    monkeypatch.setenv("CLAUDE_KEY", "c")
    a = {"provider": "openai-chat", "api_base": "http://127.0.0.1:9/v1", "auth": "none", "model": "m1"}
    b = {"provider": "anthropic", "api_base": "http://127.0.0.1:8", "api_key_env": "CLAUDE_KEY", "model": "claude-x"}
    c = {"provider": "openai-chat", "api_base": "http://127.0.0.1:7/v1", "api_key_env": "NOT_SET", "model": "z"}
    session.write_settings({**a, "active_connection": "a", "connections": {
        "a": {"name": "Local", "config": a}, "b": {"name": "Claude direct", "config": b, "models": ["claude-x"]},
        "c": {"name": "Broken", "config": c}}})
    monkeypatch.setattr(auth, "list_models", lambda key, base, timeout=5: (
        [{"slug": "m1", "name": "m1"}] if "9" in base else (_ for _ in ()).throw(ConnectionError())))
    assert cli.main(["models"]) == 0
    out, err = capsys.readouterr()
    assert out == "m1\n\nClaude direct (another saved connection):\nclaude-x\n"
    assert "Broken: Could not reach the service" in err


def test_the_model_list_offers_other_connections_models_by_name(tmp_path, monkeypatch):
    from repl_driver import Driver, wait_until
    monkeypatch.setenv("GPT_KEY", "g")
    monkeypatch.setenv("CLAUDE_KEY", "c")
    two_connections("http://127.0.0.1:9", "http://127.0.0.1:8")
    d = session.create(tmp_path, interactive=True)
    drv = Driver(d, tmp_path)
    offered = []

    def select(title, rows, **kw):                      # pick the other connection's row, as a person would
        offered.extend(rows)
        return rows.index(("claude-opus-5-5", "Claude direct"))
    drv.app.select = select
    try:
        drv.send("/model\r")
        wait_until(lambda: "Model: claude-opus-5-5" in drv.out, what="the switch")
    finally:
        drv.quit()
    assert offered == [("gpt-6-astra", "current"), ("claude-opus-5-5", "Claude direct")]
    cfg = json.loads((d / "config.json").read_text())
    assert (cfg["connection_id"], cfg["provider"], cfg["api_base"]) == ("b", "anthropic", "http://127.0.0.1:8")
