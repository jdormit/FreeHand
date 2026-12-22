"""ACP is tested through its real stdio entry point, with offline providers and MCP servers."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time

import pytest

from fakes import FakeResponses, call, say
from freehand import session

pytestmark = pytest.mark.skipif(os.name == "nt", reason="ACP is not available on Windows yet")


class Peer:
    def __init__(self):
        env = {k: v for k, v in os.environ.items()
               if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
        env["ACP_TEST_KEY"] = "offline-test"
        self.proc = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.inbox = queue.Queue()
        self.seen = []
        self.n = 0
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                self.inbox.put({"invalid_stdout": line.decode(errors="replace")})
        self.inbox.put({"eof": True})

    def send(self, method, params=None, *, notification=False):
        self.n += 1
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notification:
            msg["id"] = self.n
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()
        return self.n

    def until(self, predicate, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = self.inbox.get(timeout=max(.01, deadline - time.monotonic()))
            self.seen.append(msg)
            assert not msg.get("invalid_stdout"), msg
            assert not msg.get("eof"), self.proc.stderr.read().decode()
            if predicate(msg):
                return msg
        raise AssertionError("ACP response did not arrive")

    def response(self, rid):
        return self.until(lambda m: m.get("id") == rid)

    def request(self, method, params=None):
        msg = self.response(self.send(method, params))
        assert "error" not in msg, msg
        return msg["result"]

    def initialize(self):
        return self.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

    def new(self, cwd, servers=None):
        return self.request("session/new", {"cwd": str(cwd), "mcpServers": servers or []})["sessionId"]

    def prompt(self, sid, text):
        return self.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": text}]})

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise AssertionError("ACP did not stop on EOF")
        err = self.proc.stderr.read().decode()
        assert "Traceback" not in err, err
        assert self.proc.returncode == 0, err


@pytest.fixture
def peers():
    made = []

    def make():
        peer = Peer()
        made.append(peer)
        return peer

    yield make
    for peer in made:
        peer.close()


def configure(srv):
    session.write_settings({"api_base": srv.url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                            "model": "offline", "session_titles": "off"})


def updates(peer, kind):
    return [m["params"]["update"] for m in peer.seen if m.get("method") == "session/update"
            and m["params"]["update"]["sessionUpdate"] == kind]


def test_initialize_validation_and_stdout(peers, tmp_path):
    peer = peers()
    early = peer.response(peer.send("session/new", {"cwd": str(tmp_path), "mcpServers": []}))
    assert early["error"]["code"] == -32600
    hello = peer.initialize()
    assert hello["protocolVersion"] == 1
    assert hello["agentCapabilities"]["loadSession"]
    assert hello["agentCapabilities"]["mcpCapabilities"] == {"http": True, "sse": False}
    assert peer.response(peer.send("not/a/method"))["error"]["code"] == -32601
    for params in ({"cwd": ".", "mcpServers": []}, {"cwd": str(tmp_path), "mcpServers": [{}]}):
        assert peer.response(peer.send("session/new", params))["error"]["code"] == -32602
    sid = peer.new(tmp_path)
    assert (session.sessions_dir() / sid / "config.json").is_file()
    assert not json.loads((session.sessions_dir() / sid / "config.json").read_text())["project_instructions"]


def test_prompt_bash_stream_and_reload(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="printf acp-demo > result.txt; printf running")],
                         [say("Done ✓")], [say("Resumed")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "write a file"))["result"] == {"stopReason": "end_turn"}
        assert (tmp_path / "result.txt").read_text() == "acp-demo"
        assert "Done ✓" in "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk"))
        starts = updates(peer, "tool_call")
        ends = updates(peer, "tool_call_update")
        assert starts[0]["kind"] == "execute"
        assert ends[-1]["toolCallId"] == starts[0]["toolCallId"] and ends[-1]["status"] == "completed"
        peer.close()
        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert updates(resumed, "user_message_chunk") and updates(resumed, "tool_call")
        assert len(srv.requests) == 2
        assert resumed.response(resumed.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
        assert len(srv.requests) == 3
    finally:
        srv.close()


def test_a_long_session_is_replayed_in_full(peers, tmp_path):
    # more updates than the output queue holds, all sent before the load's response
    calls = [call("bash", k, command="true") for k in range(100)]
    srv = FakeResponses([calls, [say("Done")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "run many"))["result"] == {"stopReason": "end_turn"}
        peer.close()
        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert len(updates(resumed, "tool_call")) == len(updates(resumed, "tool_call_update")) == 100
        assert resumed.request("session/list", {})["sessions"]
    finally:
        srv.close()


def test_cancel_running_command_and_continue(peers, tmp_path):
    command = "echo $$ > command.pid; printf started; sleep 20; touch should-not-exist"
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Again")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        peer.until(lambda m: any(c.get("content", {}).get("text") == "started"
                                 for c in m.get("params", {}).get("update", {}).get("content", [])
                                 if isinstance(c, dict)))
        pid = int((tmp_path / "command.pid").read_text())
        os.kill(pid, 0)
        waiting = peer.prompt(sid, "waits for the running turn")
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(waiting)["result"] == {"stopReason": "cancelled"}
        assert peer.response(rid)["result"] == {"stopReason": "cancelled"}
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert not (tmp_path / "should-not-exist").exists()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
    finally:
        srv.close()


def test_session_mcp_stdio_is_real_private_and_literal(peers, tmp_path, monkeypatch):
    import shlex
    from test_mcp import STDIO_SERVER
    script = tmp_path / "mcp.py"
    script.write_text(STDIO_SERVER)
    # The host's literal ${...} must not be expanded using the agent's environment.
    monkeypatch.setenv("LOCAL_VALUE", "must-not-expand")
    command = session.own_command() + ' mcp call host echo ' + shlex.quote('{"text": "from ACP"}')
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Called host")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [{"name": "host", "command": sys.executable, "args": [str(script)],
                                   "env": [{"name": "FAKE_TOKEN", "value": "${LOCAL_VALUE}"}]}])
        assert peer.response(peer.prompt(sid, "use host"))["result"]["stopReason"] == "end_turn"
        output = next(i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output")
        assert "from ACP | roots: -32601 | token: ${LOCAL_VALUE}" in output
        initial = srv.requests[0]["input"][0]["content"][0]["text"]
        assert "\n- host\n" in initial and "FAKE_TOKEN" not in initial
        assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash"]
        directory = session.sessions_dir() / sid
        assert "FAKE_TOKEN" not in (directory / "config.json").read_text()
        assert "FAKE_TOKEN" not in (directory / ".state/acp-mcp.json").read_text()
        assert "mcp_servers" not in session.load_settings()
        peer.close()
        env = {**os.environ, "FREEHAND_SESSION": str(directory)}
        result = subprocess.run([sys.executable, "-m", "freehand", "mcp", "tools", "host"],
                                env=env, capture_output=True, timeout=5)
        assert result.returncode == 1 and b"reconnect" in result.stderr
    finally:
        srv.close()


def test_image_and_embedded_context_survive_reload(peers, tmp_path):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    srv = FakeResponses([[say("Saw context")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        blocks = [{"type": "image", "mimeType": "image/png", "data": png},
                  {"type": "resource", "resource": {"uri": "file:///demo.py", "text": "print('demo')"}},
                  {"type": "resource_link", "uri": "file:///reference.md", "name": "reference"}]
        peer.request("session/prompt", {"sessionId": sid, "prompt": blocks})
        parts = srv.requests[0]["input"][0]["content"]
        assert any(p["type"] == "input_image" for p in parts)
        assert "print('demo')" in parts[0]["text"] and "file:///reference.md" in parts[0]["text"]
        peer.close()
        peer = peers()
        peer.initialize()
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert any(u["content"].get("data") == png for u in updates(peer, "user_message_chunk"))
    finally:
        srv.close()


def test_load_refreshes_only_session_mcp_names(peers, tmp_path):
    srv = FakeResponses([[say("First")], [say("Second")], [say("Third")]])
    configure(srv)
    before = session.settings_path().read_bytes()
    spec = {"name": "old", "command": sys.executable, "args": ["-c", "pass"], "env": []}
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [spec])
        peer.response(peer.prompt(sid, "one"))
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path),
                                      "mcpServers": [{**spec, "name": "new"}]})
        peer.response(peer.prompt(sid, "two"))
        latest = [i for i in srv.requests[1]["input"] if i.get("role") == "user"][-1]["content"][0]["text"]
        assert "\n- new\n" in latest and "\n- old\n" not in latest and latest.endswith("two")
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        peer.response(peer.prompt(sid, "three"))
        latest = [i for i in srv.requests[2]["input"] if i.get("role") == "user"][-1]["content"][0]["text"]
        assert "No MCP servers." in latest and latest.endswith("three")
        assert session.settings_path().read_bytes() == before
    finally:
        srv.close()


def test_prompt_rejects_bad_content_and_load_rejects_traversal(peers, tmp_path):
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    for blocks in ([], [{"type": "audio", "data": "AA==", "mimeType": "audio/wav"}],
                   [{"type": "image", "data": "not base64", "mimeType": "image/png"}],
                   [{"type": "text", "text": 1}], [{"type": "resource", "resource": {}}]):
        reply = peer.response(peer.send("session/prompt", {"sessionId": sid, "prompt": blocks}))
        assert reply["error"]["code"] == -32602
    for bad in ("../elsewhere", "..", "/tmp", "not-found"):
        reply = peer.response(peer.send("session/load", {"sessionId": bad, "cwd": str(tmp_path), "mcpServers": []}))
        assert reply["error"]["code"] == -32602
    reply = peer.response(peer.send("session/load", {"sessionId": sid, "cwd": "/tmp", "mcpServers": []}))
    assert reply["error"]["code"] == -32602
    assert peer.response(peer.prompt(sid, "no credentials"))["error"]["code"] == -32000


def test_cancel_model_wait_and_stream_then_continue(peers, tmp_path, monkeypatch):
    import fakes
    original = fakes.stream_events
    entered, release = threading.Event(), threading.Event()
    count = 0

    def streaming(resp):
        nonlocal count
        count += 1
        for event in original(resp):
            yield event
            if count == 1 and event["type"] == "response.output_text.delta":
                entered.set()
                release.wait(5)

    monkeypatch.setattr(fakes, "stream_events", streaming)
    srv = FakeResponses([[say("partial")], [say("complete")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "stream")
        assert entered.wait(3)
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("content", {}).get("text") == "partial")
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "again"))["result"]["stopReason"] == "end_turn"
    finally:
        release.set()
        srv.close()


def test_eof_during_a_command_stops_it(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 20; touch should-not-exist")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        peer.prompt(sid, "wait")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        peer.close()
        assert not (tmp_path / "should-not-exist").exists()
    finally:
        srv.close()


def test_two_prompts_run_concurrently_with_distinct_cwds_and_mcp(peers, tmp_path):
    from test_acp_mcp import http_server
    barrier = threading.Barrier(2)
    command = session.own_command() + ' mcp call host echo "{}"; pwd > cwd.txt'

    def first(_):
        barrier.wait(4)
        return [call("bash", 1, command=command)]

    left, right = FakeResponses([first, [say("left finished")]]), FakeResponses([first, [say("right finished")]])
    a, b = tmp_path / "left", tmp_path / "right"
    a.mkdir()
    b.mkdir()
    try:
        peer = peers()
        peer.initialize()
        with http_server("left-only") as (spec1, _, _, _), http_server("right-only") as (spec2, _, _, _):
            configure(left)
            sid1 = peer.new(a, [spec1])
            configure(right)
            sid2 = peer.new(b, [spec2])
            r1, r2 = peer.prompt(sid1, "left"), peer.prompt(sid2, "right")
            pending = {r1, r2}
            while pending:
                msg = peer.until(lambda m: m.get("id") in pending)
                assert msg["result"]["stopReason"] == "end_turn"
                pending.remove(msg["id"])
            for provider, word, folder in ((left, "left-only", a), (right, "right-only", b)):
                output = next(i["output"] for i in provider.requests[1]["input"]
                              if i.get("type") == "function_call_output")
                assert word in output
                assert (folder / "cwd.txt").read_text().strip() == str(folder)
            assert {m["params"]["sessionId"] for m in peer.seen if m.get("method") == "session/update"} == {sid1, sid2}
    finally:
        left.close()
        right.close()


def test_bad_json_notifications_and_large_frame(peers):
    peer = peers()
    peer.proc.stdin.write(b'{bad json}\n[]\n')
    peer.proc.stdin.flush()
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32700)["id"] is None
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32600)["id"] is None
    peer.initialize()
    peer.send("unknown/notification", notification=True)
    peer.send("session/cancel", {"sessionId": "not-found"}, notification=True)
    before = len(peer.seen)
    assert peer.response(peer.send("unknown/request"))["error"]["code"] == -32601
    assert len(peer.seen) == before + 1
    peer.proc.stdin.write(b" " * (16 * 1024 * 1024 + 1))
    peer.proc.stdin.flush()
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32600)["id"] is None
    peer.close()


def test_cancel_while_waiting_for_model_response(peers, tmp_path):
    entered, release = threading.Event(), threading.Event()

    def wait(_):
        entered.set()
        release.wait(5)
        return [say("late")]

    srv = FakeResponses([wait, [say("continued")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait for model")
        assert entered.wait(3)
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
    finally:
        release.set()
        srv.close()


def test_a_client_that_does_not_read_stdout_cannot_hold_the_agent_open():
    env = {k: v for k, v in os.environ.items()
           if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
    proc = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        payload = b'{"jsonrpc":"2.0","id":1,"method":"unknown"}\n' * 2000
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        assert proc.wait(8) == 0
        assert b"Traceback" not in proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def test_a_prompt_another_process_took_first_is_reported_as_not_sent(tmp_path):
    import fcntl
    from freehand import acp, control
    srv = FakeResponses([[say("sent the second time")]])
    configure(srv)
    out = []
    server = acp.Server(out.append)

    def ask(rid, method, params):
        server.receive(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode())
        deadline = time.monotonic() + 10
        while not any(m.get("id") == rid for m in out):
            assert time.monotonic() < deadline, "ACP response did not arrive"
            time.sleep(.01)
        return next(m for m in out if m.get("id") == rid)

    try:
        ask(1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = ask(2, "session/new", {"cwd": str(tmp_path), "mcpServers": []})["result"]["sessionId"]
        ctl = server.sessions[sid].ctl
        work = ctl.work

        def taken_first(*args):
            # another Freehand process takes the session after send() found it free and before the turn locks it
            ctl.work = work
            with open(ctl.dir / ".state" / "session.lock", "a+") as elsewhere:
                fcntl.flock(elsewhere, fcntl.LOCK_EX | fcntl.LOCK_NB)
                work(*args)

        ctl.work = taken_first
        prompt = {"sessionId": sid, "prompt": [{"type": "text", "text": "never recorded"}]}
        error = ask(3, "session/prompt", prompt)["error"]
        assert error["code"] == -32000 and "not sent" in error["message"]
        assert not srv.requests
        assert [e for e in control.history(ctl.dir) if e["type"] == "user"] == []
        ctl.worker.join(5)
        assert ask(4, "session/prompt", prompt)["result"] == {"stopReason": "end_turn"}
        assert [e["text"] for e in control.history(ctl.dir) if e["type"] == "user"] == ["never recorded"]
    finally:
        server.close()
        srv.close()


def test_a_sender_waiting_for_room_is_released_when_the_client_stops_reading(monkeypatch):
    from freehand import acp
    read_end, write_end = os.pipe()                    # a client that never reads: the pipe fills, then nothing moves
    monkeypatch.setattr(sys, "stdout", os.fdopen(write_end, "w"))
    monkeypatch.setattr(acp.Stdio, "STALL_S", .3)
    wire = acp.Stdio()
    # far more than the pipe and the queue hold; in a thread, so that a sender left waiting fails the test, not hangs it
    sender = threading.Thread(target=lambda: [wire.send({"n": n, "text": "x" * 1000}) for n in range(1000)],
                              daemon=True)
    try:
        sender.start()
        sender.join(3)
        assert not sender.is_alive() and wire.stopped.is_set()
    finally:
        wire.done.set()
        wire.thread.join(2)
        os.close(read_end)
        sys.stdout.close()


@pytest.mark.parametrize("event", ["retry", "transport_fallback"])
def test_retry_notice_separates_repeated_partial_text_without_echoing_errors(tmp_path, event):
    from types import SimpleNamespace
    from freehand.acp import Conversation
    messages = []
    ctl = SimpleNamespace(dir=tmp_path, listeners=[])
    conv = Conversation(ctl, None, messages.append)
    conv.active = True
    conv.event({"type": "text", "delta": "partial"})
    conv.event({"type": event, "error": "private-provider-credential", "message": "private-provider-credential"})
    conv.event({"type": "text", "delta": "replacement"})
    text = "".join(m["params"]["update"]["content"]["text"] for m in messages)
    assert "retry" in text.lower() and "private-provider-credential" not in text
    assert text.startswith("partial") and text.endswith("replacement")


def answer(peer, rid, result):
    peer.proc.stdin.write((json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}) + "\n").encode())
    peer.proc.stdin.flush()


def options(found):
    return {o["id"]: o for o in found}


def test_a_prompt_sent_during_a_turn_waits_and_gets_its_own_response(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 1")], [say("first done")], [say("second done")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        first = peer.prompt(sid, "first")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        second = peer.prompt(sid, "second question")
        assert peer.response(first)["result"] == {"stopReason": "end_turn"}
        answered = len(peer.seen)
        assert peer.response(second)["result"] == {"stopReason": "end_turn"}
        later = "".join(m["params"]["update"].get("content", {}).get("text", "") for m in peer.seen[answered:]
                        if m.get("method") == "session/update")
        assert "second done" in later and "first done" not in later
        assert "second question" in json.dumps(srv.requests[2]["input"][-1])
    finally:
        srv.close()


def test_steering_joins_the_running_turn_and_is_refused_when_idle(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 1")], [say("steered")]])
    configure(srv)
    try:
        peer = peers()
        assert peer.initialize()["_meta"]["steering"]["supported"] is True
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "start")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        steer = {"sessionId": sid, "prompt": [{"type": "text", "text": "use tabs please"}]}
        assert peer.request("_session/steering", steer) == {"outcome": "injected"}
        assert peer.response(rid)["result"] == {"stopReason": "end_turn"}
        assert len(srv.requests) == 2 and "use tabs please" in json.dumps(srv.requests[1]["input"])
        idle = {**steer, "_meta": {"steering": {"idleBehavior": "promptRequired"}}}
        assert peer.request("_session/steering", idle) == {"outcome": "promptRequired"}
        assert peer.request("_session/steering", steer) == {"outcome": "failed"}
    finally:
        srv.close()


def test_a_client_with_forms_is_asked_whether_to_trust_a_new_folder(peers, tmp_path):
    (tmp_path / "AGENTS.md").write_text("PROJECT-RULE-MARKER\n")
    srv = FakeResponses([[say("ok")]])
    configure(srv)
    try:
        peer = peers()
        peer.request("initialize", {"protocolVersion": 1, "clientCapabilities": {"elicitation": {"form": {}}}})
        rid = peer.send("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        asked = peer.until(lambda m: m.get("method") == "elicitation/create")
        assert str(tmp_path.resolve()) in asked["params"]["message"]
        answer(peer, asked["id"], {"action": "accept", "content": {"trust": "trusted"}})
        result = peer.response(rid)["result"]
        assert session.trust(tmp_path) is True
        assert "trust" in options(result["configOptions"])
        assert peer.response(peer.prompt(result["sessionId"], "hi"))["result"]["stopReason"] == "end_turn"
        assert "PROJECT-RULE-MARKER" in json.dumps(srv.requests[0]["input"])
        # A folder already decided is not asked about again.
        assert "sessionId" in peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        assert sum(m.get("method") == "elicitation/create" for m in peer.seen) == 1
    finally:
        srv.close()


def test_the_trust_option_settles_an_undecided_folder_before_the_first_message(peers, tmp_path):
    (tmp_path / "AGENTS.md").write_text("PROJECT-RULE-MARKER\n")
    srv = FakeResponses([[say("ok")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        result = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        sid = result["sessionId"]
        assert options(result["configOptions"])["trust"]["currentValue"] == "untrusted"
        got = peer.request("session/set_config_option", {"sessionId": sid, "configId": "trust", "value": "trusted"})
        assert options(got["configOptions"])["trust"]["currentValue"] == "trusted"
        assert session.trust(tmp_path) is True
        assert peer.response(peer.prompt(sid, "hi"))["result"]["stopReason"] == "end_turn"
        assert "PROJECT-RULE-MARKER" in json.dumps(srv.requests[0]["input"])
        assert any("trust" not in options(u["configOptions"]) for u in updates(peer, "config_option_update"))
        late = peer.response(peer.send("session/set_config_option",
                                       {"sessionId": sid, "configId": "trust", "value": "untrusted"}))
        assert late["error"]["code"] == -32602
    finally:
        srv.close()


def test_models_of_other_connections_are_offered_and_picking_one_moves_the_session(peers, tmp_path):
    srv = FakeResponses([])
    configure(srv)
    try:
        a = {"provider": "openai-responses", "api_base": srv.url, "api_key_env": "ACP_TEST_KEY", "model": "offline"}
        b = {"provider": "openai-chat", "api_base": "http://127.0.0.1:9/v1", "auth": "none", "model": "other-m"}
        settings = session.load_settings()
        settings.update(active_connection="a", connections={
            "a": {"name": "Main", "config": a, "models": ["offline", "fake-a"]},
            "b": {"name": "Local", "config": b, "models": ["other-m"]}})
        session.write_settings(settings)
        peer = peers()
        peer.initialize()
        result = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        sid = result["sessionId"]
        assert options(result["configOptions"])["model"]["currentValue"] == "offline"
        value = "freehand-connection:b:other-m"

        def offers(m):
            update = m.get("params", {}).get("update", {})
            return update.get("sessionUpdate") == "config_option_update" and any(
                o["value"] == value for o in options(update["configOptions"])["model"]["options"])
        update = peer.until(offers)["params"]["update"]
        names = {o["value"]: o["name"] for o in options(update["configOptions"])["model"]["options"]}
        assert names[value] == "other-m (Local)" and "fake-a" in names
        for unknown in ("freehand-connection:zzz:other-m", "", " padded", 7):
            bad = peer.response(peer.send("session/set_config_option",
                                          {"sessionId": sid, "configId": "model", "value": unknown}))
            assert bad["error"]["code"] == -32602
        got = peer.request("session/set_config_option", {"sessionId": sid, "configId": "model", "value": value})
        assert options(got["configOptions"])["model"]["currentValue"] == "other-m"
        cfg = json.loads((session.sessions_dir() / sid / "config.json").read_text())
        assert (cfg["connection_id"], cfg["provider"]) == ("b", "openai-chat")
        assert session.load_settings()["active_connection"] == "a"
    finally:
        srv.close()


def test_a_model_id_that_is_not_offered_can_be_set(peers, tmp_path):
    srv = FakeResponses([])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        got = peer.request("session/set_config_option", {"sessionId": sid, "configId": "model", "value": "typed-m"})
        model = options(got["configOptions"])["model"]
        assert model["currentValue"] == "typed-m" and "typed-m" in [o["value"] for o in model["options"]]
        assert json.loads((session.sessions_dir() / sid / "config.json").read_text())["model"] == "typed-m"
    finally:
        srv.close()


def test_commands_and_skills_are_offered_and_a_slash_command_is_expanded(peers, tmp_path):
    skill = tmp_path / ".freehand" / "skills" / "tidy"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: tidy\ndescription: Tidy the code\n---\nDo it.\n")
    srv = FakeResponses([[say("Tidied.")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        offered = peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate")
                             == "available_commands_update")["params"]["update"]["availableCommands"]
        assert "tidy" not in {c["name"] for c in offered}          # an untrusted folder's skills are left out
        peer.request("session/set_config_option", {"sessionId": sid, "configId": "trust", "value": "trusted"})
        offered = updates(peer, "available_commands_update")[-1]["availableCommands"]
        assert {"name": "tidy", "description": "Tidy the code"} in offered
        assert all(set(c) == {"name", "description"} for c in offered)
        assert peer.response(peer.prompt(sid, "/tidy src"))["result"]["stopReason"] == "end_turn"
    finally:
        srv.close()
    sent = json.dumps(srv.requests[0]["input"])
    assert json.dumps(f"Use the `tidy` skill: read {skill / 'SKILL.md'} first and follow it.\n\nsrc")[1:-1] in sent


def test_sessions_are_listed_resumed_without_replay_and_closed(peers, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    srv = FakeResponses([[say("one")], [say("two")], [say("three")]])
    configure(srv)
    try:
        peer = peers()
        caps = peer.initialize()["agentCapabilities"]["sessionCapabilities"]
        assert set(caps) == {"list", "resume", "close"}
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "first"))["result"]["stopReason"] == "end_turn"
        elsewhere = peer.new(other)
        assert peer.response(peer.prompt(elsewhere, "second"))["result"]["stopReason"] == "end_turn"
        listed = peer.request("session/list", {"cwd": str(tmp_path)})["sessions"]
        assert [x["sessionId"] for x in listed] == [sid] and listed[0]["updatedAt"]
        assert {x["sessionId"] for x in peer.request("session/list", {})["sessions"]} >= {sid, elsewhere}
        assert peer.response(peer.send("session/list", {"cursor": "nope"}))["error"]["code"] == -32602
        assert peer.request("session/close", {"sessionId": sid}) == {}
        gone = peer.response(peer.prompt(sid, "closed"))
        assert gone["error"]["code"] == -32602
        before = len(peer.seen)
        result = peer.request("session/resume", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert "configOptions" in result
        assert not any(m.get("params", {}).get("update", {}).get("sessionUpdate") == "user_message_chunk"
                       for m in peer.seen[before:])
        assert peer.response(peer.prompt(sid, "again"))["result"]["stopReason"] == "end_turn"
        assert "first" in json.dumps(srv.requests[2]["input"])
    finally:
        srv.close()


def test_context_use_and_cost_are_reported(peers, tmp_path):
    srv = FakeResponses([[say("hello")]])
    session.write_settings({"api_base": srv.url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                            "model": "gpt-6-astra", "session_titles": "off", "context_window": 100000})
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "hi"))["result"]["stopReason"] == "end_turn"
        last = updates(peer, "usage_update")[-1]
        assert last["size"] == 100000 and last["used"] > 0
        assert last["cost"]["currency"] == "USD" and last["cost"]["amount"] > 0
    finally:
        srv.close()


def test_the_title_given_after_the_first_exchange_is_sent(peers, tmp_path):
    srv = FakeResponses([[say("Hello there.")], [say("Greeting the agent")]])
    session.write_settings({"api_base": srv.url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                            "model": "offline"})
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "hi"))["result"]["stopReason"] == "end_turn"
        named = peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate")
                           == "session_info_update")
        assert named["params"] == {"sessionId": sid, "update": {"sessionUpdate": "session_info_update",
                                                                 "title": "Greeting the agent"}}
    finally:
        srv.close()


def test_a_session_another_acp_client_holds_is_followed_read_only(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 1.5; printf one")], [say("Finished there")]])
    configure(srv)
    try:
        first = peers()
        first.initialize()
        sid = first.new(tmp_path)
        asked = first.prompt(sid, "work elsewhere")
        first.until(lambda m: m.get("method") == "session/update"
                    and m["params"]["update"]["sessionUpdate"] == "tool_call")
        second = peers()
        second.initialize()
        second.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert [u["content"]["text"] for u in updates(second, "user_message_chunk")] == ["work elsewhere"]
        assert not updates(second, "tool_call")         # still running there: shown once it has its result
        refused = second.response(second.prompt(sid, "from here"))["error"]
        assert refused["code"] == -32000 and "another ACP client" in refused["message"]
        assert first.response(asked)["result"] == {"stopReason": "end_turn"}
        second.until(lambda m: m.get("method") == "session/update"
                     and "Finished there" in str(m["params"]["update"].get("content", "")))
        assert [u["status"] for u in updates(second, "tool_call_update")] == ["completed"]
        assert len(updates(second, "tool_call")) == 1
        assert len(srv.requests) == 2
    finally:
        srv.close()


def test_a_session_running_headless_is_followed_and_taken_up_once_it_ends(peers, tmp_path):
    srv = FakeResponses([[say("Ready")], [call("bash", 1, command="sleep 1.5; printf two")], [say("Headless done")],
                         [say("Back here")]])
    configure(srv)
    try:
        first = peers()
        first.initialize()
        sid = first.new(tmp_path)
        assert first.response(first.prompt(sid, "start"))["result"] == {"stopReason": "end_turn"}
        first.close()
        env = {k: v for k, v in os.environ.items()
               if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
        env["ACP_TEST_KEY"] = "offline-test"
        headless = subprocess.Popen([sys.executable, "-m", "freehand", "--resume", sid, "-p", "run headless"],
                                    cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.monotonic() + 10
        while not session.running(session.sessions_dir() / sid):
            assert time.monotonic() < deadline and headless.poll() is None, headless.stderr.read()
            time.sleep(.05)
        peer = peers()
        peer.initialize()
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        refused = peer.response(peer.prompt(sid, "too early"))["error"]
        assert refused["code"] == -32000 and "another Freehand process" in refused["message"]
        assert headless.wait(15) == 0, headless.stderr.read()
        peer.until(lambda m: m.get("method") == "session/update"
                   and "Headless done" in str(m["params"]["update"].get("content", "")))
        said = [u["content"]["text"] for u in updates(peer, "user_message_chunk")]
        assert said == ["start", "run headless"]
        assert len(updates(peer, "tool_call")) == 1
        assert peer.response(peer.prompt(sid, "continue"))["result"] == {"stopReason": "end_turn"}
        assert "Back here" in "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk"))
        user_turns = [m for m in srv.requests[-1]["input"] if m.get("role") == "user"]
        assert len(user_turns) >= 3                     # the headless turn was taken up before this one
    finally:
        srv.close()
