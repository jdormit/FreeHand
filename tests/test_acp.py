"""`freehand acp`: the Agent Client Protocol over a real process's standard input and output, against a scripted
model API."""
from __future__ import annotations

import base64
import json
import os
import queue
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from fakes import FakeResponses, call, say
from freehand import acp, mcp, session
from test_mcp import STDIO_SERVER

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5E"
                       "rkJggg==")


class Client:
    """An editor's side of ACP: starts `freehand acp`, sends requests, and keeps every message it gets in order."""

    def __init__(self, cwd: Path, stderr: Path) -> None:
        self.err = open(stderr, "wb")
        self.p = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], cwd=cwd, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.err)
        self.got: queue.Queue = queue.Queue()
        self.seen: list[dict] = []
        self.raw: list[bytes] = []
        self.next_id = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.p.stdout:
            self.raw.append(line)
            self.got.put(json.loads(line))
        self.got.put(None)

    def send(self, message: dict) -> None:
        self.p.stdin.write((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode())
        self.p.stdin.flush()

    def start(self, method: str, params: dict | None = None) -> int:
        self.next_id += 1
        self.send({"id": self.next_id, "method": method, "params": params or {}})
        return self.next_id

    def wait(self, test, timeout: float = 60) -> dict:
        """The next message for which *test* holds; the ones before it are kept in self.seen."""
        end = time.time() + timeout
        while True:
            try:
                m = self.got.get(timeout=max(0.01, end - time.time()))
            except queue.Empty:
                raise AssertionError(f"timed out; got {json.dumps(self.seen[-5:])[:3000]}") from None
            assert m is not None, "the agent exited: " + Path(self.err.name).read_text()[-3000:]
            self.seen.append(m)
            if test(m):
                return m

    def answer(self, rid: int, timeout: float = 60) -> dict:
        return self.wait(lambda m: m.get("id") == rid and "method" not in m, timeout)

    def request(self, method: str, params: dict | None = None, timeout: float = 60) -> dict:
        return self.answer(self.start(method, params), timeout)

    def updates(self, since: int = 0) -> list[dict]:
        return [m["params"]["update"] for m in self.seen[since:] if m.get("method") == "session/update"]

    def close(self) -> None:
        try:
            self.p.stdin.close()
            self.p.wait(30)
        finally:
            if self.p.poll() is None:
                self.p.kill()
            self.err.close()


@pytest.fixture()
def work(tmp_path):
    w = tmp_path / "work"
    w.mkdir()
    return w


@pytest.fixture()
def editor(tmp_path, work):
    clients: list[Client] = []

    def start(capabilities: dict | None = None) -> Client:
        c = Client(work, tmp_path / f"acp-stderr-{len(clients)}.txt")
        clients.append(c)
        assert c.request("initialize", {"protocolVersion": 1, "clientCapabilities": capabilities or {}})["result"]
        return c
    yield start
    for c in clients:
        c.close()


def model(script, **settings):
    srv = FakeResponses(script)
    session.save_setting("api_base", srv.url)
    session.save_setting("session_titles", "off")      # naming a session would take a scripted reply
    for key, value in settings.items():
        session.save_setting(key, value)
    return srv


def text_of(updates: list[dict], kind: str) -> str:
    return "".join(u["content"]["text"] for u in updates if u["sessionUpdate"] == kind)


def test_initialize_says_what_this_agent_does_and_nothing_runs_before_it(tmp_path, work):
    c = Client(work, tmp_path / "stderr.txt")
    try:
        early = c.request("session/new", {"cwd": str(work), "mcpServers": []})
        assert early["error"]["code"] == -32600
        result = c.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})["result"]
        assert result["protocolVersion"] == 1
        caps = result["agentCapabilities"]
        assert caps["loadSession"] is True
        assert caps["promptCapabilities"] == {"image": True, "audio": False, "embeddedContext": True}
        assert caps["mcpCapabilities"] == {"http": True, "sse": False}
        assert set(caps["sessionCapabilities"]) == {"list", "close", "resume"}
        assert result["agentInfo"]["name"] == "freehand" and result["authMethods"] == []
        assert result["_meta"] == {"steering": {"supported": True}}       # where agent-shell looks for it
        assert c.request("session/set_mode", {"sessionId": "x", "modeId": "plan"})["error"]["code"] == -32601
        assert c.request("session/prompt", {"sessionId": "nope", "prompt": []})["error"]["code"] == -32002
        c.send({"id": 99, "method": "session/new", "params": {"cwd": "relative/path", "mcpServers": []}})
        assert c.answer(99)["error"]["code"] == -32602
        c.p.stdin.write(b"this is not json\n")
        c.p.stdin.flush()
        assert c.wait(lambda m: m.get("error", {}).get("code") == -32700)
    finally:
        c.close()
    assert c.p.returncode == 0
    assert all(line.endswith(b"\n") and line.count(b"\n") == 1 for line in c.raw)   # one message per line


def test_a_prompt_streams_the_command_its_output_and_the_reply_then_ends_the_turn(editor, work):
    srv = model([[call("bash", 1, command="echo made > made.txt && echo printed", description="Write a file")],
                 [say("Wrote made.txt.")]], context_window=100000)
    try:
        c = editor()
        sid = c.request("session/new", {"cwd": str(work), "mcpServers": []})["result"]["sessionId"]
        mark = len(c.seen)
        done = c.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "make a file"}]})
    finally:
        srv.close()
    assert done["result"] == {"stopReason": "end_turn"}
    assert (work / "made.txt").read_text() == "made\n"
    ups = c.updates(mark)
    kinds = [u["sessionUpdate"] for u in ups]
    started = next(u for u in ups if u["sessionUpdate"] == "tool_call")
    assert started["title"] == "Write a file" and started["kind"] == "execute" and started["status"] == "in_progress"
    assert started["rawInput"]["command"].startswith("echo made")
    finished = [u for u in ups if u["sessionUpdate"] == "tool_call_update" and u.get("status")]
    assert [u["status"] for u in finished] == ["completed"] and finished[0]["toolCallId"] == started["toolCallId"]
    shown = finished[0]["content"][0]["content"]["text"]
    assert "```bash\necho made > made.txt && echo printed\n```" in shown and "printed" in shown
    assert text_of(ups, "agent_message_chunk") == "Wrote made.txt."
    assert kinds.index("tool_call") < kinds.index("agent_message_chunk")
    usage = [u for u in ups if u["sessionUpdate"] == "usage_update"]
    assert usage and usage[-1]["size"] == 100000 and usage[-1]["used"] > 0
    # what the model got is what it gets anywhere else: one tool, and the context block before the first message
    assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash"]
    first = srv.requests[0]["input"][0]["content"][0]["text"]
    assert first.startswith("<context>") and first.endswith("make a file")


def test_cancel_stops_the_running_command_and_the_prompt_ends_cancelled(editor, work):
    srv = model([[call("bash", 1, command="sleep 30", description="Wait")], [say("never asked")]])
    try:
        c = editor()
        sid = c.request("session/new", {"cwd": str(work), "mcpServers": []})["result"]["sessionId"]
        rid = c.start("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "wait"}]})
        c.wait(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        t0 = time.time()
        c.send({"method": "session/cancel", "params": {"sessionId": sid}})
        done = c.answer(rid)
    finally:
        srv.close()
    assert done["result"] == {"stopReason": "cancelled"} and time.time() - t0 < 20
    assert [u["status"] for u in c.updates() if u["sessionUpdate"] == "tool_call_update" and u.get("status")] \
        == ["failed"]
    assert len(srv.requests) == 1


def test_a_session_is_listed_loaded_with_its_history_and_resumed(editor, work):
    srv = model([[call("bash", 1, command="echo hi", description="Say hi")], [say("Said hi.")], [say("Again.")]])
    try:
        first = editor()
        sid = first.request("session/new", {"cwd": str(work), "mcpServers": []})["result"]["sessionId"]
        first.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "greet"}]})
        first.close()

        c = editor()
        listed = c.request("session/list", {"cwd": str(work)})["result"]["sessions"]
        assert [s["sessionId"] for s in listed] == [sid] and listed[0]["cwd"] == str(work)
        assert listed[0]["title"] == "greet" and listed[0]["updatedAt"]
        assert c.request("session/list", {"cwd": "/elsewhere"})["result"] == {"sessions": []}
        assert c.request("session/list", {"cursor": "zz"})["error"]["code"] == -32602
        mark = len(c.seen)
        loaded = c.request("session/load", {"sessionId": sid, "cwd": str(work), "mcpServers": []})
        assert "configOptions" in loaded["result"]
        replay = c.updates(mark)                    # everything before the answer
        assert [u["sessionUpdate"] for u in replay] == ["user_message_chunk", "tool_call", "tool_call_update",
                                                        "agent_message_chunk"]
        assert replay[0]["content"]["text"] == "greet"         # without the context block
        assert replay[2]["status"] == "completed" and "hi" in replay[2]["content"][0]["content"]["text"]
        assert replay[3]["content"]["text"] == "Said hi."
        again = c.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "more"}]})
        assert again["result"]["stopReason"] == "end_turn"
        assert c.request("session/close", {"sessionId": sid})["result"] == {}
        assert c.request("session/close", {"sessionId": sid})["result"] == {}     # closing twice is fine
        assert c.request("session/prompt", {"sessionId": sid, "prompt": []})["error"]["code"] == -32002
        mark = len(c.seen)
        assert c.request("session/resume", {"sessionId": sid, "cwd": str(work), "mcpServers": []})["result"]
        assert not [u for u in c.updates(mark) if u["sessionUpdate"] != "available_commands_update"]
        assert c.request("session/load", {"sessionId": "../x", "cwd": str(work), "mcpServers": []})["error"][
            "code"] == -32002
    finally:
        srv.close()
    # the model went on from the loaded conversation
    assert any("Said hi." in json.dumps(i) for i in srv.requests[2]["input"])


def test_the_editor_s_mcp_servers_are_reached_from_bash_and_kept_private(editor, work, tmp_path):
    script = tmp_path / "fake_mcp.py"
    script.write_text(STDIO_SERVER)
    command = session.own_command() + """ mcp call My-Files echo '{"text": "from the model"}'"""
    srv = model([[call("bash", 1, command=command, description="Use the tool")], [say("Called it.")]])
    try:
        session.set_trust(work, True)
        c = editor()
        servers = [{"name": "My Files", "command": sys.executable, "args": [str(script)],
                    "env": [{"name": "FAKE_TOKEN", "value": "secret-9"}]}]
        sid = c.request("session/new", {"cwd": str(work), "mcpServers": servers})["result"]["sessionId"]
        c.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "use it"}]})
    finally:
        srv.close()
    first = srv.requests[0]["input"][0]["content"][0]["text"]
    assert "<mcp_servers>" in first and "\n- My-Files\n" in first
    assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash"]            # no tool was added
    output = next(i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output")
    assert output.startswith("from the model | roots: -32601 | token: secret-9\n[exit 0")
    kept = session.sessions_dir() / sid / mcp.SESSION_FILE
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    assert "secret-9" not in json.dumps(session.load_settings())               # not the person's own settings
    # the editor sees the tool's output, which here repeats the key; the agent itself never echoes env values
    assert all("secret-9" not in json.dumps(u.get("rawInput")) for u in c.updates())


def test_models_and_efforts_are_config_options(editor, work):
    srv = model([])
    try:
        c = editor()
        made = c.request("session/new", {"cwd": str(work), "mcpServers": []})["result"]
        sid, options = made["sessionId"], {o["id"]: o for o in made["configOptions"]}
        current = options["model"]["currentValue"]
        assert options["model"]["category"] == "model" and options["model"]["type"] == "select"
        assert current in [o["value"] for o in options["model"]["options"]]
        if "reasoning_effort" in options:
            effort = options["reasoning_effort"]
            assert effort["category"] == "thought_level"
            choice = effort["options"][0]["value"]
            got = c.request("session/set_config_option", {"sessionId": sid, "configId": "reasoning_effort",
                                                          "value": choice})["result"]["configOptions"]
            assert {o["id"]: o for o in got}["reasoning_effort"]["currentValue"] == choice
            cfg = json.loads((session.sessions_dir() / sid / "config.json").read_text())
            assert cfg["reasoning_effort"] == choice
        bad = c.request("session/set_config_option", {"sessionId": sid, "configId": "model", "value": "no-such"})
        assert bad["error"]["code"] == -32602
        assert c.request("session/set_config_option", {"sessionId": sid, "configId": "mode",
                                                       "value": "plan"})["error"]["code"] == -32602
    finally:
        srv.close()


def test_other_connections_models_are_offered_and_picking_one_moves_the_session(editor, work):
    srv = model([])
    try:
        a = {"provider": "openai-responses", "api_base": srv.url}
        b = {"provider": "openai-chat", "api_base": "http://127.0.0.1:9/v1", "auth": "none", "model": "other-m"}
        settings = session.load_settings()
        settings.update(active_connection="a", connections={
            "a": {"name": "Main", "config": a, "models": ["fake-a"]},
            "b": {"name": "Local", "config": b, "models": ["other-m"]}})
        session.write_settings(settings)
        c = editor()
        sid = c.request("session/new", {"cwd": str(work), "mcpServers": []})["result"]["sessionId"]
        value = "freehand-connection:b:other-m"

        def offers(m):
            update = m.get("params", {}).get("update", {})
            return update.get("sessionUpdate") == "config_option_update" and any(
                o["value"] == value for opt in update["configOptions"] if opt["id"] == "model" for o in opt["options"])
        update = c.wait(offers)["params"]["update"]
        names = {o["value"]: o["name"] for opt in update["configOptions"] if opt["id"] == "model"
                 for o in opt["options"]}
        assert names[value] == "other-m (Local)" and "fake-a" in names
        got = c.request("session/set_config_option", {"sessionId": sid, "configId": "model", "value": value})
        assert {o["id"]: o for o in got["result"]["configOptions"]}["model"]["currentValue"] == "other-m"
        cfg = json.loads((session.sessions_dir() / sid / "config.json").read_text())
        assert (cfg["connection_id"], cfg["provider"], cfg["api_base"]) == ("b", "openai-chat", "http://127.0.0.1:9/v1")
        assert session.load_settings()["active_connection"] == "a"
    finally:
        srv.close()


def test_skills_and_commands_are_offered_and_a_slash_command_is_expanded(editor, work):
    skill = work / ".freehand" / "skills" / "tidy"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: tidy\ndescription: Tidy the code\n---\nDo it.\n")
    srv = model([[say("Tidied.")]])
    try:
        session.set_trust(work, True)
        c = editor()
        sid = c.request("session/new", {"cwd": str(work), "mcpServers": []})["result"]["sessionId"]
        offered = c.wait(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate")
                         == "available_commands_update")["params"]["update"]["availableCommands"]
        assert {"name": "tidy", "description": "Tidy the code"} in offered
        assert all(set(cmd) == {"name", "description"} for cmd in offered)
        c.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "/tidy src"}]})
    finally:
        srv.close()
    sent = srv.requests[0]["input"][0]["content"][0]["text"]
    assert sent.rsplit("</context>", 1)[1].strip() == (
        f"Use the `tidy` skill: read {skill / 'SKILL.md'} first and follow it.\n\nsrc")


def test_attached_files_and_images_become_the_message(editor, work):
    srv = model([[say("Seen.")]])
    try:
        c = editor()
        sid = c.request("session/new", {"cwd": str(work), "mcpServers": []})["result"]["sessionId"]
        prompt = [{"type": "text", "text": "Compare"},
                  {"type": "resource_link", "uri": f"file://{work}/a%20b.py", "name": "a b.py"},
                  {"type": "text", "text": " with"},
                  {"type": "resource", "resource": {"uri": f"file://{work}/c.py", "text": "print(1)"}},
                  {"type": "image", "mimeType": "image/png", "data": base64.b64encode(PNG).decode()}]
        assert c.request("session/prompt", {"sessionId": sid, "prompt": prompt})["result"]["stopReason"] == "end_turn"
        audio = [{"type": "audio", "mimeType": "audio/wav", "data": ""}]
        assert c.request("session/prompt", {"sessionId": sid, "prompt": audio})["error"]["code"] == -32602
    finally:
        srv.close()
    parts = srv.requests[0]["input"][0]["content"]
    text = parts[0]["text"].rsplit("</context>", 1)[1].strip()
    assert text == f"Compare [a b.py]({work}/a b.py) with {work}/c.py:\n```\nprint(1)\n```"
    assert parts[1]["type"] == "input_image" and parts[1]["image_url"].startswith("data:image/png;base64,")


def test_a_session_without_credentials_is_refused_with_what_to_do(editor, work, monkeypatch):
    session.save_setting("session_titles", "off")
    c = editor()                                    # the default service, OpenAI, and no key or sign-in
    got = c.request("session/new", {"cwd": str(work), "mcpServers": []})
    assert got["error"]["code"] == -32000 and "freehand login" in got["error"]["message"]


def test_nothing_but_protocol_reaches_standard_output(tmp_path, work, monkeypatch):
    """A tool or library that prints must not break the editor's stream: it goes to standard error."""
    out, err = tmp_path / "out", tmp_path / "err"
    code = ("import sys, os; from freehand import acp; sys.stdin = open(os.devnull)\n"
            "import threading\n"
            "def stray():\n    print('stray print'); os.system('echo stray child')\n"
            "acp.Agent.initialize = (lambda f: lambda self, *a: (stray(), f(self, *a))[1])(acp.Agent.initialize)\n"
            "sys.stdin = sys.__stdin__; sys.exit(acp.main())")
    with open(out, "wb") as o, open(err, "wb") as e:
        p = subprocess.run([sys.executable, "-c", code], input=b'{"jsonrpc":"2.0","id":1,"method":"initialize"}\n',
                           stdout=o, stderr=e, cwd=work, timeout=60, env={**os.environ})
    assert p.returncode == 0
    lines = out.read_bytes().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["result"]["protocolVersion"] == 1
    assert b"stray print" in err.read_bytes() and b"stray child" in err.read_bytes()


def test_prompt_content_and_mcp_shapes():
    text, images = acp.prompt_input([{"type": "text", "text": "a"}, {"type": "text", "text": "b"},
                                     {"type": "resource", "resource": {"uri": "file:///x.bin", "blob": "AA==",
                                                                       "mimeType": "application/octet-stream"}}])
    assert text == "a b [/x.bin](/x.bin)" and images == []
    with pytest.raises(acp.RpcError):
        acp.prompt_input("not a list")
    specs = acp.mcp_specs([{"name": "web docs", "type": "http", "url": "https://x/mcp",
                            "headers": [{"name": "Authorization", "value": "Bearer t"}]},
                           {"name": "local", "command": "/bin/srv", "args": ["--stdio"], "env": []}])
    assert specs == {"web-docs": {"url": "https://x/mcp", "headers": {"Authorization": "Bearer t"}},
                     "local": {"command": "/bin/srv", "args": ["--stdio"]}}
    with pytest.raises(acp.RpcError):
        acp.mcp_specs([{"name": "old", "type": "sse", "url": "https://x/sse", "headers": []}])


# ---- trust, steering, prompts that overlap --------------------------------------------------------------------- #
FORMS = {"elicitation": {"form": {}}}


def project(work: Path) -> None:
    (work / "AGENTS.md").write_text("Project rule: say banana.\n")
    skill = work / ".freehand" / "skills" / "tidy"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: tidy\ndescription: Tidy the code\n---\nDo it.\n")


def options_of(answer: dict) -> dict:
    return {o["id"]: o for o in answer["result"]["configOptions"]}


def is_update(kind: str):
    return lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == kind


@pytest.mark.parametrize("form", [{}, None])            # acp.el names the mode with an empty value
def test_a_new_folder_is_asked_about_in_a_form_and_the_answer_is_kept(editor, work, form):
    project(work)
    srv = model([[say("ok")]])
    try:
        c = editor({"elicitation": {"form": form}})
        rid = c.start("session/new", {"cwd": str(work), "mcpServers": []})
        asked = c.wait(lambda m: m.get("method") == "elicitation/create")
        p = asked["params"]
        assert p["mode"] == "form" and p["requestId"] == rid and str(work) in p["message"]
        schema = p["requestedSchema"]
        assert schema["required"] == ["trust"]
        assert [o["const"] for o in schema["properties"]["trust"]["oneOf"]] == ["trusted", "untrusted"]
        c.send({"id": asked["id"], "result": {"action": "accept", "content": {"trust": "trusted"}}})
        made = c.answer(rid)
        assert options_of(made)["trust"]["currentValue"] == "trusted"
        assert session.trust(work) is True                        # recorded as the terminal records it
        sid = made["result"]["sessionId"]
        mark = len(c.seen)
        c.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}]})
        # with the first message the question is settled: the setting goes
        gone = [u for u in c.updates(mark) if u["sessionUpdate"] == "config_option_update"]
        assert gone and "trust" not in {o["id"] for o in gone[0]["configOptions"]}
    finally:
        srv.close()
    first = srv.requests[0]["input"][0]["content"][0]["text"]
    assert "Project rule: say banana." in first and "tidy" in first
    # a folder already decided is not asked about again
    c2 = editor(FORMS)
    assert "result" in c2.request("session/new", {"cwd": str(work), "mcpServers": []})
    assert not [m for m in c2.seen if m.get("method") == "elicitation/create"]


def test_a_declined_form_leaves_the_folder_undecided_and_the_setting_can_answer(editor, work):
    project(work)
    srv = model([[say("ok")]])
    try:
        c = editor(FORMS)
        rid = c.start("session/new", {"cwd": str(work), "mcpServers": []})
        asked = c.wait(lambda m: m.get("method") == "elicitation/create")
        c.send({"id": asked["id"], "result": {"action": "decline"}})
        made = c.answer(rid)
        assert session.trust(work) is None
        assert options_of(made)["trust"]["currentValue"] == "untrusted"
        sid = made["result"]["sessionId"]
        offered = c.wait(is_update("available_commands_update"))["params"]["update"]["availableCommands"]
        assert "tidy" not in {cmd["name"] for cmd in offered}            # the project's skills are left out
        got = c.request("session/set_config_option", {"sessionId": sid, "configId": "trust", "value": "trusted"})
        assert options_of(got)["trust"]["currentValue"] == "trusted" and session.trust(work) is True
        offered = c.updates()[-1]
        assert offered["sessionUpdate"] == "available_commands_update"
        assert "tidy" in {cmd["name"] for cmd in offered["availableCommands"]}
        c.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}]})
        late = c.request("session/set_config_option", {"sessionId": sid, "configId": "trust", "value": "untrusted"})
        assert late["error"]["code"] == -32602                       # the first message has gone: nothing to set
    finally:
        srv.close()
    assert "Project rule: say banana." in srv.requests[0]["input"][0]["content"][0]["text"]


def test_without_forms_nothing_is_asked_and_the_setting_is_there(editor, work):
    project(work)
    srv = model([[say("ok")]])
    try:
        c = editor()
        made = c.request("session/new", {"cwd": str(work), "mcpServers": []})
        assert not [m for m in c.seen if m.get("method") == "elicitation/create"]
        trust = options_of(made)["trust"]
        assert trust["currentValue"] == "untrusted" and trust["type"] == "select" and "category" not in trust
        sid = made["result"]["sessionId"]
        c.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}]})
    finally:
        srv.close()
    assert session.trust(work) is None
    assert "Project rule" not in srv.requests[0]["input"][0]["content"][0]["text"]


def test_an_editor_that_goes_away_mid_question_does_not_hang_the_agent(tmp_path, work):
    srv = model([])
    try:
        c = Client(work, tmp_path / "stderr.txt")
        c.request("initialize", {"protocolVersion": 1, "clientCapabilities": FORMS})
        c.start("session/new", {"cwd": str(work), "mcpServers": []})
        c.wait(lambda m: m.get("method") == "elicitation/create")
        c.p.stdin.close()
        assert c.p.wait(30) == 0
    finally:
        srv.close()
        c.err.close()
    assert session.trust(work) is None


def test_a_steer_reaches_the_model_at_its_next_step_within_the_running_turn(editor, work):
    srv = model([[call("bash", 1, command="sleep 2", description="Wait a little")], [say("Changed course.")]])
    try:
        c = editor()
        sid = c.request("session/new", {"cwd": str(work), "mcpServers": []})["result"]["sessionId"]
        rid = c.start("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "start"}]})
        c.wait(is_update("tool_call"))
        steer = {"sessionId": sid, "prompt": [{"type": "text", "text": "use tabs instead"}],
                 "_meta": {"steering": {"idleBehavior": "promptRequired"}}}
        assert c.request("_session/steering", steer)["result"] == {"outcome": "injected"}
        assert c.answer(rid)["result"] == {"stopReason": "end_turn"}
        # no turn running: left to the editor to send as a prompt, as it asked; refused when it did not ask
        assert c.request("_session/steering", steer)["result"] == {"outcome": "promptRequired"}
        bare = {"sessionId": sid, "prompt": [{"type": "text", "text": "x"}]}
        assert c.request("_session/steering", bare)["result"] == {"outcome": "failed"}
    finally:
        srv.close()
    assert len(srv.requests) == 2
    assert "use tabs instead" in json.dumps(srv.requests[1]["input"][-1])
    # the editor shows the steer itself: it is not sent back as a user message
    assert not [u for u in c.updates() if u["sessionUpdate"] == "user_message_chunk"]


def test_a_prompt_sent_while_the_model_works_waits_its_turn(editor, work):
    srv = model([[call("bash", 1, command="sleep 1", description="Wait")], [say("First done.")],
                 [say("Second done.")]])
    try:
        c = editor()
        sid = c.request("session/new", {"cwd": str(work), "mcpServers": []})["result"]["sessionId"]
        first = c.start("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "one"}]})
        c.wait(is_update("tool_call"))
        second = c.start("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "two"}]})
        a, b = c.answer(first), c.answer(second)
    finally:
        srv.close()
    assert a["result"] == b["result"] == {"stopReason": "end_turn"}
    assert c.seen.index(a) < c.seen.index(b)
    assert "two" not in json.dumps(srv.requests[1]["input"])                  # not mixed into the first turn
    assert srv.requests[2]["input"][-1]["content"][0]["text"] == "two"


def test_a_cancel_also_drops_the_prompts_waiting(editor, work):
    srv = model([[call("bash", 1, command="sleep 30", description="Wait")], [say("never")]])
    try:
        c = editor()
        sid = c.request("session/new", {"cwd": str(work), "mcpServers": []})["result"]["sessionId"]
        first = c.start("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "one"}]})
        c.wait(is_update("tool_call"))
        second = c.start("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "two"}]})
        time.sleep(0.3)                                                   # it is waiting
        c.send({"method": "session/cancel", "params": {"sessionId": sid}})
        a, b = c.answer(first), c.answer(second)
    finally:
        srv.close()
    assert a["result"] == b["result"] == {"stopReason": "cancelled"}
    assert len(srv.requests) == 1
