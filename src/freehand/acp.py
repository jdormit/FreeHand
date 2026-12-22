"""ACP v1 over newline-delimited JSON-RPC on stdio; no changes to the agent's tools or loop."""
from __future__ import annotations

import base64
import binascii
import contextlib
import datetime
import json
import os
import queue
import re
import select
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from freehand import __version__, acp_mcp, control, mcp, session, ui, usercommands
from freehand.runtime import osutil
from freehand.runtime.agent import image_part

MAX_BYTES = 16 * 1024 * 1024
TRUST = "trust"
# The value of a model another saved connection serves: picking it moves the session to that connection.
OTHER_CONNECTION = "freehand-connection:"
DEFERRED = object()     # a request answered later, from another thread
LIST_PAGE = 100
BUSY_ELSEWHERE = ("Session is running in another Freehand process; the prompt was not sent. Its turn is shown "
                  "here as it goes; send again once it ends.")
READ_ONLY = ("This session is open in another ACP client. It can be read here, with what that client does as it "
             "happens; send prompts from that client, or close it there first.")


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        self.code, self.message = code, message


def string(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value or "\x00" in value:
        raise RpcError(-32602, f"{key} must be a nonempty string.")
    return value


def content(blocks: Any) -> tuple[str, list[tuple[str, bytes]]]:
    if not isinstance(blocks, list) or not blocks:
        raise RpcError(-32602, "prompt must be a nonempty list of content blocks.")
    texts, images = [], []
    for block in blocks:
        if not isinstance(block, dict):
            raise RpcError(-32602, "Content blocks must be objects.")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise RpcError(-32602, "Text content must be a string.")
            texts.append(text)
        elif kind == "resource_link":
            texts.append(f"{string(block, 'name')}: {string(block, 'uri')}")
        elif kind in ("image", "resource"):
            resource = block if kind == "image" else block.get("resource")
            if not isinstance(resource, dict):
                raise RpcError(-32602, "resource must be an object.")
            label = "image" if kind == "image" else string(resource, "uri")
            if kind == "resource" and isinstance(resource.get("text"), str):
                texts.append(f"{label}:\n{resource['text']}")
                continue
            try:
                data = base64.b64decode(string(resource, "data" if kind == "image" else "blob"), validate=True)
            except (ValueError, binascii.Error):
                raise RpcError(-32602, "Invalid base64 content.") from None
            mime = resource.get("mimeType", "")
            if isinstance(mime, str) and mime.startswith("image/"):
                part = image_part(data)
                if not part or not part["image_url"].startswith(f"data:{mime};"):
                    raise RpcError(-32602, "Unsupported image format or mismatched MIME type.")
                images.append((label, data))
            elif kind == "resource":
                try:
                    texts.append(f"{label}:\n{data.decode('utf-8')}")
                except UnicodeDecodeError:
                    raise RpcError(-32602, "Binary resources other than images are not supported.") from None
            else:
                raise RpcError(-32602, "Image content requires a supported image MIME type.")
        else:
            raise RpcError(-32602, "Unsupported prompt content type.")
    text = "\n\n".join(texts)
    if len(images) > control.IMAGES_MAX or not (text.strip() or images):
        raise RpcError(-32602, "The prompt is empty or contains too many images (maximum 8).")
    return text, images


class Conversation:
    def __init__(self, ctl: control.Controller, broker: acp_mcp.Broker | None, write: Callable[[dict], None]):
        # No broker: another ACP client has this session open, and this one only follows what it does.
        self.ctl, self.broker, self.write = ctl, broker, write
        self.shown = 0                      # history entries the client has, for following another process's turn
        self.lock = threading.RLock()
        self.active = False
        self.cancelled = False
        self.cancel_done = threading.Event()
        self.cancel_done.set()
        self.status = "error"
        self.not_sent = False               # the turn ended before the prompt was recorded
        self.tool: str | None = None
        self.output = ""
        self.finished: threading.Thread | None = None
        # Prompts sent while one runs wait their turn, each with its own response; a cancel drops them.
        self.waiting: list[tuple[Any, str, list[tuple[str, bytes]], Callable[[Any, dict], None]]] = []
        self.prompted = False
        self.models: list[str] = []
        self.others: list[tuple[dict[str, Any], list[str]]] = []
        ctl.listeners.append(self.event)

    def update(self, **update: Any) -> None:
        self.write({"jsonrpc": "2.0", "method": "session/update",
                    "params": {"sessionId": self.ctl.dir.name, "update": update}})

    def text(self, kind: str, text: str) -> None:
        if text:
            self.update(sessionUpdate=kind, content={"type": "text", "text": text})

    def start_tool(self, event: dict[str, Any]) -> None:
        self.tool = uuid.uuid4().hex
        self.output = ""
        args = event.get("args") or {}
        name = event.get("name", "tool")
        self.update(sessionUpdate="tool_call", toolCallId=self.tool, title=str(args.get("description") or name),
                    kind="execute" if name == "bash" else "other", status="in_progress", rawInput=args)

    def tool_update(self, text: str, status: str) -> None:
        if self.tool:
            self.update(sessionUpdate="tool_call_update", toolCallId=self.tool, status=status,
                        content=[{"type": "content", "content": {"type": "text", "text": text}}])

    def event(self, event: dict[str, Any]) -> None:
        if event["type"] == "title" and event.get("title"):    # named after the turn, maybe once it has ended
            self.update(sessionUpdate="session_info_update", title=event["title"])
            return
        with self.lock:
            if event["type"] == "external":
                self.follow(event["history"], done=not self.ctl.elsewhere)
                return
            if not self.active:
                return
            kind = event["type"]
            if kind == "model_call":
                self.usage()
            elif kind in ("text", "reasoning"):
                self.text("agent_message_chunk" if kind == "text" else "agent_thought_chunk", event.get("delta", ""))
            elif kind in ("retry", "transport_fallback"):
                # ACP chunks cannot be retracted; separate a restarted response from its partial predecessor.
                self.text("agent_message_chunk", "\n\n[Retrying the model request; partial output may repeat.]\n\n")
            elif kind == "tool_start":
                self.start_tool(event)
            elif kind == "tool_output" and self.tool:
                self.output = (self.output + event.get("delta", ""))[:control.OUTPUT_MAX]
                self.tool_update(self.output, "in_progress")
            elif kind == "tool_end":
                self.tool_update(event.get("output", ""), "completed" if event.get("ok") else "failed")
                self.tool = None
            elif kind == "turn_end":
                self.status = event["status"]
                self.shown = len(control.history(self.ctl.dir))   # this turn's own entries are not followed again
                self.usage()
                # only a session another process took first ends in an error with the message handed back
                self.not_sent = self.status == "error" and bool(event.get("not_sent"))
                if self.status not in ("replied", "interrupted", "error"):
                    self.text("agent_message_chunk", event.get("summary", ""))

    def message(self, blocks: Any) -> tuple[str, list[tuple[str, bytes]]]:
        """The prompt's text and images; `/name words` becomes the text that command or skill stands for."""
        text, images = content(blocks)
        if text.lstrip().startswith("/"):
            text = usercommands.expand(self.ctl.cwd, text, self.trusted()) or text
        return text, images

    def usage(self) -> None:
        """How full the context window is, and what the session has cost when that is known."""
        state = self.ctl.state()
        window = state.get("context_window")
        if not window:                                  # ACP needs both numbers
            return
        update: dict[str, Any] = {"used": int(state.get("context_tokens") or 0), "size": int(window)}
        meta = self.ctl.agent.meta
        # On a subscription the cost would be an estimate at API prices, not what the person pays.
        if meta.get("cost_known", True) and meta.get("input_tokens") and not session.on_plan(meta):
            update["cost"] = {"amount": round(float(meta.get("cost_usd") or 0), 6), "currency": "USD"}
        self.update(sessionUpdate="usage_update", **update)

    def prompt(self, rid: Any, blocks: Any, finish: Callable[[Any, dict], None]) -> None:
        if self.broker is None:
            raise RpcError(-32000, READ_ONLY)
        text, images = self.message(blocks)
        with self.lock:
            if session.credentials_problem(self.ctl.agent.cfg):
                raise RpcError(-32000, "Authentication required. Run `freehand login` in a terminal first.")
            if self.active:
                self.waiting.append((rid, text, images, finish))
                return
            if self.ctl.locked_elsewhere():
                raise RpcError(-32000, BUSY_ELSEWHERE)
            self.active = True
        try:
            self.start(rid, text, images, finish)
        except Exception:
            self.active = False
            raise

    def start(self, rid: Any, text: str, images: list[tuple[str, bytes]],
              finish: Callable[[Any, dict], None]) -> None:
        with self.lock:
            self.cancelled, self.status, self.not_sent = False, "error", False
            offered, self.prompted = self.ctl.fresh and not self.prompted, True
        self.ctl.send(text, images)
        if offered:                                    # the folder's trust is settled by the first message
            self.update(sessionUpdate="config_option_update", configOptions=self.config_options())

        def wait() -> None:
            self.ctl.worker.join()
            while True:
                self.cancel_done.wait()
                with self.lock:
                    if not self.cancel_done.is_set():
                        continue
                    if self.tool:
                        self.tool_update(self.output, "failed")
                        self.tool = None
                    reasons = {"replied": "end_turn", "done": "end_turn", "stopped_refusal": "refusal",
                               "stopped_max_turns": "max_turn_requests", "context_full": "max_tokens"}
                    if self.not_sent:
                        # -32000 as for the busy check in prompt(): nothing was recorded, so the client may resend
                        reply = {"error": {"code": -32000, "message": BUSY_ELSEWHERE}}
                    elif self.cancelled or self.status == "interrupted":
                        reply = {"result": {"stopReason": "cancelled"}}
                    elif self.status in reasons:
                        reply = {"result": {"stopReason": reasons[self.status]}}
                    else:
                        reply = {"error": {"code": -32603,
                                           "message": "The Freehand turn failed or reached a usage limit."}}
                    finish(rid, reply)
                    self.next()
                    return

        self.finished = threading.Thread(target=wait, name="freehand-acp-prompt", daemon=True)
        self.finished.start()

    def next(self) -> None:
        """Start the prompt that waited longest, or become idle."""
        while True:
            with self.lock:
                if not self.waiting or self.ctl.closed:
                    self.active = False
                    return
                rid, text, images, finish = self.waiting.pop(0)
            try:
                self.start(rid, text, images, finish)
                return
            except Exception:  # noqa: BLE001  (its own error; the ones after it still run)
                finish(rid, {"error": {"code": -32000, "message": "Freehand could not start this prompt."}})

    def steer(self, blocks: Any, meta: Any) -> dict[str, Any]:
        """agent-shell's `_session/steering`: the text joins the running turn and the model reads it at its next
        step, as a message typed during a turn does in the terminal."""
        text, images = self.message(blocks)
        steering = meta.get("steering") if isinstance(meta, dict) else None
        idle = isinstance(steering, dict) and steering.get("idleBehavior") == "promptRequired"
        # The controller's lock first: its events reach event() holding it.
        with self.ctl.lock, self.lock:
            if self.active and not self.cancelled and self.ctl.busy and not self.ctl.stopping:
                try:
                    self.ctl.send(text, images, mode="steer")
                except control.ControlError:
                    return {"outcome": "failed"}
                return {"outcome": "injected"}
        return {"outcome": "promptRequired" if idle else "failed"}

    # ---- what the client can choose: model, reasoning effort, and trust until the first message ---------------- #
    def trusted(self) -> bool:
        return self.ctl.agent.cfg.get("project_instructions", True) is not False

    def commands(self) -> list[dict[str, str]]:
        return [{"name": c["name"], "description": c["description"] or c["name"]}
                for c in usercommands.available(self.ctl.cwd, self.trusted())]

    def announce(self) -> None:
        """Sent once the session is open: the commands a `/` offers, and the models to choose from."""
        self.update(sessionUpdate="available_commands_update", availableCommands=self.commands())
        self.find_models()

    def config_options(self) -> list[dict[str, Any]]:
        cfg, pending = self.ctl.agent.cfg, self.ctl.pending
        model = str(pending.get("model") or cfg.get("model") or "")
        models = list(dict.fromkeys([model, *self.models])) if model else list(self.models)
        choices = [{"value": m, "name": m} for m in models]
        choices += [{"value": f"{OTHER_CONNECTION}{c['id']}:{m}", "name": f"{m} ({c['name']})"}
                    for c, found in self.others for m in found]
        options = [{"id": "model", "name": "Model", "category": "model", "type": "select", "currentValue": model,
                    "options": choices}]
        efforts = session.model_efforts(cfg, model)
        if efforts:
            effort = str(pending.get("reasoning_effort") or cfg.get("reasoning_effort") or "")
            if effort not in efforts:
                effort = str(session.fit_effort(effort, efforts))
            options.append({"id": "reasoning_effort", "name": "Reasoning effort", "category": "thought_level",
                            "type": "select", "currentValue": effort,
                            "options": [{"value": e, "name": ui.effort_label(e, efforts)} for e in efforts]})
        if self.ctl.fresh and not self.prompted:   # it decides what the first message carries
            options.append({"id": TRUST, "name": "Trust this folder",
                            "description": "Whether its AGENTS.md and project skills are given to the model",
                            "type": "select", "currentValue": "trusted" if self.trusted() else "untrusted",
                            "options": [{"value": "trusted", "name": "Trusted",
                                         "description": "its AGENTS.md and project skills are loaded"},
                                        {"value": "untrusted", "name": "Not trusted",
                                         "description": "its AGENTS.md and project skills are left out"}]})
        return options

    def set_option(self, key: Any, value: Any) -> list[dict[str, Any]]:
        option = next((o for o in self.config_options() if o["id"] == key), None)
        # A model ID may be typed, as after /model in the terminal: a service need not list all it serves.
        typed = key == "model" and isinstance(value, str) and value.strip() == value != "" and \
            not value.startswith(OTHER_CONNECTION)
        if option is None or not typed and value not in [o["value"] for o in option["options"]]:
            raise RpcError(-32602, "Unknown configuration option or value.")
        if key == TRUST:
            self.set_trust(value == "trusted")
            return self.config_options()
        connection = None
        if key == "model" and value.startswith(OTHER_CONNECTION):
            connection, value = value[len(OTHER_CONNECTION):].split(":", 1)
        try:
            self.ctl.configure(key, value, connection)     # during a turn: applied once it is over
        except control.ControlError as exc:
            raise RpcError(-32602, str(exc)) from None
        if connection is not None:                         # the session's own list and the others are another's now
            self.models = [value]
            self.others = [(c, found) for c, found in self.others if c["id"] != connection]
            self.find_models()
        if key == "model":
            efforts = session.model_efforts(self.ctl.agent.cfg, value)
            effort = self.ctl.pending.get("reasoning_effort") or self.ctl.agent.cfg.get("reasoning_effort")
            if efforts and effort not in efforts:
                self.ctl.configure("reasoning_effort", session.fit_effort(effort, efforts))
        return self.config_options()

    def set_trust(self, trusted: bool) -> None:
        """Recorded for the folder, as the terminal records its answer, and used by this session."""
        session.set_trust(self.ctl.cwd, trusted)
        path = self.ctl.dir / "config.json"
        cfg = json.loads(osutil.read_text(path))
        cfg["project_instructions"] = trusted
        session._atomic_write_json(path, cfg)
        self.ctl.agent.cfg["project_instructions"] = trusted
        # the project's own commands and skills come and go with it
        self.update(sessionUpdate="available_commands_update", availableCommands=self.commands())

    def find_models(self) -> None:
        """Listing models can be a network call, so it runs in the background; the client is told of changes."""
        def fetch() -> None:
            cfg = dict(self.ctl.agent.cfg)
            try:
                found = [m for m in ui.offered_models(cfg) if isinstance(m, str) and m]
            except Exception:  # noqa: BLE001  (no key or no network: the current model is still offered)
                found = []
            try:
                others = [(c, [m for m in got if isinstance(m, str) and m])
                          for c, got in ui.other_models(cfg, self.ctl.cwd) if isinstance(got, list)]
            except Exception:  # noqa: BLE001
                others = []
            if self.ctl.closed or ((found or self.models) == self.models and others == self.others):
                return
            self.models, self.others = found or self.models, others
            self.update(sessionUpdate="config_option_update", configOptions=self.config_options())
        threading.Thread(target=fetch, name="freehand-acp-models", daemon=True).start()

    def cancel(self) -> None:
        with self.lock:
            dropped, self.waiting = self.waiting, []
        for rid, _, _, finish in dropped:
            finish(rid, {"result": {"stopReason": "cancelled"}})
        with self.lock:
            if not self.active:
                return
            self.cancelled = True
            self.cancel_done.clear()
        try:
            self.ctl.interrupt()
            if self.broker:
                self.broker.cancel()
        finally:
            self.cancel_done.set()

    def replay(self) -> None:
        with self.lock:
            self.follow(control.history(self.ctl.dir), done=not self.ctl.elsewhere)

    def follow(self, history: list[dict[str, Any]], done: bool) -> None:
        """Send the entries of *history* the client does not have yet. While another process runs the turn, a
        command still running there waits until it has its result: a tool call is shown once, finished."""
        if len(history) < self.shown:       # rewound elsewhere: what the client has stays, new entries follow
            self.shown = len(history)
        new = history[self.shown:]
        if not done and new and new[-1]["type"] == "tool" and not new[-1].get("done"):
            new = new[:-1]
        self.shown += len(new)
        for event in new:
            self.show(event)
        if new and done:
            self.usage()

    def show(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind in ("user", "assistant", "thought"):
            self.text({"user": "user_message_chunk", "assistant": "agent_message_chunk",
                       "thought": "agent_thought_chunk"}[kind], event.get("text", ""))
            for name in event.get("pictures", []):
                data, mime = self.ctl.image_file(str(self.ctl.dir / "images" / name))
                self.update(sessionUpdate="user_message_chunk", content={"type": "image", "mimeType": mime,
                                                                        "data": base64.b64encode(data).decode()})
        elif kind == "tool":
            self.start_tool(event)
            self.tool_update(event.get("output", ""), "completed" if event.get("ok") else "failed")
            self.tool = None

    def close(self) -> None:
        self.cancel()
        self.ctl.closed = True
        self.ctl.suggestions.cancel()
        if self.ctl.tail:
            self.ctl.tail.set()
        if self.finished:
            self.finished.join(10)
        if self.broker:
            self.broker.close()
        self.ctl.listeners.remove(self.event)


class Server:
    def __init__(self, write: Callable[[dict], None], overrides: dict[str, Any] | None = None):
        self.write, self.overrides = write, overrides or {}
        self.initialized = False
        self.sessions: dict[str, Conversation] = {}
        self.pending: set[Any] = set()
        self.lock = threading.Lock()
        self.forms = False                              # the client can show a form (elicitation)
        self.asked: dict[str, list[Any]] = {}           # our requests waiting for the client's answer
        self.closing = False
        self.then: Callable[[], None] | None = None     # sent after the response being written

    def ask(self, method: str, params: dict[str, Any]) -> dict[str, Any] | None:
        """A request to the client; its result, or None after an error or once the client has gone."""
        rid = "freehand-" + uuid.uuid4().hex
        box: list[Any] = [threading.Event(), None]
        with self.lock:
            if self.closing:
                return None
            self.asked[rid] = box
        self.write({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        box[0].wait()
        result = box[1].get("result") if isinstance(box[1], dict) else None
        return result if isinstance(result, dict) else None

    def ask_trust(self, cwd: Path) -> None:
        """Asked as the terminal asks it. Declined or unanswered, the folder stays undecided, and the session's
        trust option can still settle it before the first message."""
        result = self.ask("elicitation/create", {
            "mode": "form",
            "message": f"Do you trust the files in this folder?\n{session.project_key(cwd)}\n\nEither way, commands "
                       "run with your permissions: Freehand has no sandbox. Use a container for code you do not trust.",
            "requestedSchema": {"type": "object", "required": [TRUST], "properties": {TRUST: {
                "type": "string", "title": "Trust this folder",
                "oneOf": [{"const": "trusted", "title": "Yes, I trust this folder",
                           "description": "its AGENTS.md and project skills are loaded"},
                          {"const": "untrusted", "title": "No",
                           "description": "its AGENTS.md and project skills are left out"}]}}}})
        answer = result.get("content") if result and result.get("action") == "accept" else None
        choice = answer.get(TRUST) if isinstance(answer, dict) else None
        if choice in ("trusted", "untrusted"):
            session.set_trust(cwd, choice == "trusted")

    def finish(self, rid: Any, reply: dict[str, Any], then: Callable[[], None] | None = None) -> None:
        with self.lock:
            self.write({"jsonrpc": "2.0", "id": rid, **reply})
            self.pending.discard(rid)
        if then is not None:
            then()

    def receive(self, raw: bytes) -> None:
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return
        if (isinstance(msg, dict) and "method" not in msg and isinstance(msg.get("id"), str)
                and ("result" in msg or "error" in msg)):
            with self.lock:                             # the client's answer to one of our requests
                box = self.asked.pop(msg["id"], None)
            if box is not None:
                box[1] = msg
                box[0].set()
            return
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str)
                or ("id" in msg and type(msg["id"]) not in (int, str, type(None)))):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}})
            return
        method, rid = msg["method"], msg.get("id")
        notification = "id" not in msg
        if notification and method != "session/cancel":
            return
        if not notification:
            with self.lock:
                if rid in self.pending:
                    # Do not send a second response bearing the id of the still-running request.
                    self.write({"jsonrpc": "2.0", "id": None,
                                "error": {"code": -32600, "message": "Duplicate outstanding request id"}})
                    return
                self.pending.add(rid)
        params = msg.get("params", {})
        self.then = None
        reply = self.reply(lambda: self.dispatch(method, params, rid))
        if reply is not None and not notification:
            self.finish(rid, reply, self.then)

    @staticmethod
    def reply(run: Callable[[], Any]) -> dict[str, Any] | None:
        """The response to a request, or None when it is answered later."""
        try:
            result = run()
            return None if result is DEFERRED else {"result": result}
        except RpcError as exc:
            return {"error": {"code": exc.code, "message": exc.message}}
        except ValueError:
            return {"error": {"code": -32602, "message": "Invalid session or MCP configuration."}}
        except control.ControlError:
            return {"error": {"code": -32000, "message": "Session is busy or unavailable."}}
        except Exception:
            # Client MCP values and provider errors may carry secrets. Protocol diagnostics must not echo them.
            return {"error": {"code": -32603, "message": "Freehand could not complete the request."}}

    def dispatch(self, method: str, params: dict[str, Any], rid: Any) -> Any:
        if not isinstance(params, dict):
            raise RpcError(-32602, "params must be an object.")
        if method == "initialize":
            if self.initialized:
                raise RpcError(-32600, "Already initialized.")
            if type(params.get("protocolVersion")) is not int or params["protocolVersion"] < 1:
                raise RpcError(-32602, "protocolVersion must be a positive integer.")
            if not isinstance(params.get("clientCapabilities", {}), dict):
                raise RpcError(-32602, "clientCapabilities must be an object.")
            self.initialized = True
            asks = (params.get("clientCapabilities") or {}).get("elicitation")
            self.forms = isinstance(asks, dict) and "form" in asks    # Emacs' acp.el names it with an empty value
            return {"protocolVersion": 1, "agentInfo": {"name": "freehand", "version": __version__},
                    "agentCapabilities": {"loadSession": True,
                                          "promptCapabilities": {"image": True, "embeddedContext": True},
                                          "mcpCapabilities": {"http": True, "sse": False},
                                          "sessionCapabilities": {"list": {}, "resume": {}, "close": {}}},
                    "authMethods": [],
                    # not ACP itself: a prompt sent into the running turn (agent-shell's `_session/steering`)
                    "_meta": {"steering": {"supported": True}}}
        if not self.initialized:
            raise RpcError(-32600, "Initialize the connection first.")
        if method == "session/new" and self.forms and session.trust(self.folder(params)) is None:
            # The client's answer arrives on the thread that reads, so the question is asked from another.
            def ask() -> None:
                self.ask_trust(self.folder(params))
                then: list[Callable[[], None]] = []
                reply = self.reply(lambda: self.open(params, load=False, then=then))
                self.finish(rid, reply or {}, then[0] if then else None)
            threading.Thread(target=ask, name="freehand-acp-trust", daemon=True).start()
            return DEFERRED
        if method in ("session/new", "session/load", "session/resume"):
            then = []
            result = self.open(params, load=method != "session/new", replay=method == "session/load", then=then)
            self.then = then[0]
            return result
        if method == "session/list":
            return self.list(params)
        if method not in ("session/prompt", "session/cancel", "session/set_config_option", "_session/steering",
                          "session/close"):
            raise RpcError(-32601, "Method not found")
        sid = string(params, "sessionId")
        conv = self.sessions.get(sid)
        if conv is None:
            raise RpcError(-32602, "Unknown sessionId; create or load the session first.")
        if method == "session/cancel":
            conv.cancel()
        elif method == "session/close":
            self.sessions.pop(sid, None)
            conv.close()
        elif method == "session/set_config_option":
            return {"configOptions": conv.set_option(params.get("configId"), params.get("value"))}
        elif method == "_session/steering":
            return conv.steer(params.get("prompt"), params.get("_meta"))
        else:
            conv.prompt(rid, params.get("prompt"), self.finish)
            return DEFERRED
        return {}

    @staticmethod
    def folder(params: dict[str, Any]) -> Path:
        cwd = Path(string(params, "cwd"))
        if not cwd.is_absolute() or not cwd.is_dir():
            raise RpcError(-32602, "cwd must be an existing absolute directory.")
        return cwd.resolve()

    @staticmethod
    def list(params: dict[str, Any]) -> dict[str, Any]:
        """Saved sessions, the most recently used first; in *cwd* only when it is given."""
        cwd = params.get("cwd")
        if cwd is not None:
            cwd = str(Server.folder(params))
        found = [x for x in session.all_sessions()
                 if cwd is None or (x.get("cwd") and str(Path(x["cwd"]).resolve()) == cwd)]
        cursor = params.get("cursor") or "0"
        if not isinstance(cursor, str) or not cursor.isdigit() or int(cursor) > len(found):
            raise RpcError(-32602, "Invalid cursor.")
        start = int(cursor)
        listed = []
        for x in found[start:start + LIST_PAGE]:
            entry = {"sessionId": x["id"], "cwd": x.get("cwd") or ""}
            if x.get("title"):
                entry["title"] = x["title"]
            with contextlib.suppress(TypeError, ValueError, OverflowError, OSError):
                entry["updatedAt"] = datetime.datetime.fromtimestamp(float(x["asked"]),
                                                                     datetime.timezone.utc).isoformat()
            listed.append(entry)
        result: dict[str, Any] = {"sessions": listed}
        if start + LIST_PAGE < len(found):
            result["nextCursor"] = str(start + LIST_PAGE)
        return result

    def open(self, params: dict[str, Any], *, load: bool, then: list[Callable[[], None]],
             replay: bool = True) -> dict[str, Any]:
        """*then* receives what to send once the response is out."""
        if len(self.sessions) >= 64 and (not load or params.get("sessionId") not in self.sessions):
            raise RpcError(-32001, "Too many open sessions; start another ACP connection.")
        cwd = self.folder(params)
        specs = acp_mcp.validate(params.get("mcpServers"), cwd)
        if load:
            sid = string(params, "sessionId")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sid):
                raise RpcError(-32602, "Invalid sessionId.")
            directory = session.sessions_dir() / sid
            if directory.is_symlink() or not (directory / "config.json").is_file():
                raise RpcError(-32602, "Session not found.")
            config = json.loads(osutil.read_text((directory / "config.json")))
            if Path(config["workdir"]).resolve() != cwd:
                raise RpcError(-32602, "cwd does not match the saved session directory.")
            old = self.sessions.get(sid)
            if old:
                if old.active:
                    raise RpcError(-32000, "Cannot load a session while a prompt is running.")
                old.close()
                del self.sessions[sid]
        else:
            directory = session.create(cwd, interactive=True, overrides=self.overrides)
        try:
            broker: acp_mcp.Broker | None = acp_mcp.Broker(directory, specs)
        except acp_mcp.SessionHeld:
            if not load:
                raise
            broker = None                   # read only: what that client does is followed here
        try:
            # A turn another Freehand process is running is followed (Controller.watch) until it ends; a prompt
            # sent meanwhile is refused, as in the browser and the terminal.
            ctl = control.Controller(directory, cwd)
            known = acp_mcp.servers(session.load_settings(), directory)
            names = [name for name, spec in known.items() if not spec.get("_acp_removed")]
            ctl.mcp_names = names
            if load and not ctl.fresh:
                ctl.mcp_refresh = ("<context>\nMCP connections have been refreshed for this session. "
                                   "The current server list replaces the earlier list.\n"
                                   + (mcp.note(names, session.own_command() + " mcp") if names else "No MCP servers.")
                                   + "\n</context>")
            conv = Conversation(ctl, broker, self.write)
            if load and replay:
                conv.replay()
            elif load:
                conv.shown = len(control.history(directory))     # the client has the session already
            self.sessions[directory.name] = conv
        except Exception:
            if "ctl" in locals():
                ctl.closed = True
                ctl.suggestions.cancel()
            if broker:
                broker.close()
            raise
        then.append(conv.announce)
        options = {"configOptions": conv.config_options()}
        return options if load else {"sessionId": directory.name, **options}

    def close(self) -> None:
        with self.lock:                                 # nobody answers our requests any more
            self.closing = True
            for box in self.asked.values():
                box[0].set()
        for conv in self.sessions.values():
            conv.cancel()
        for conv in self.sessions.values():
            conv.close()


class Stdio:
    """Bounded output: memory stays bounded however slowly the client reads, and a client that stops reading holds up a
    sender (and with it a cancellation) for at most STALL_S, after which it counts as gone."""
    STALL_S = 5                      # how long the client may leave one message unread before it counts as gone

    def __init__(self):
        self.queue: queue.Queue[bytes] = queue.Queue(maxsize=128)
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.write, name="freehand-acp-stdout", daemon=True)
        self.thread.start()

    def send(self, msg: dict[str, Any]) -> None:
        if self.stopped.is_set():
            return
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        # A burst, such as the replay of a long session on session/load, outruns the writer even while the client
        # reads: wait for room. write() decides when the client has stopped reading, and sets stopped then.
        while not self.stopped.is_set():
            with contextlib.suppress(queue.Full):
                self.queue.put(data, timeout=.1)
                return

    def write(self) -> None:
        fd = sys.stdout.fileno()
        os.set_blocking(fd, False)
        try:
            while not self.stopped.is_set():
                try:
                    data = memoryview(self.queue.get(timeout=.1))
                except queue.Empty:
                    if self.done.is_set():
                        return
                    continue
                deadline = time.monotonic() + self.STALL_S
                while data and not self.stopped.is_set():
                    if time.monotonic() > deadline:
                        self.stopped.set()
                        break
                    if select.select([], [fd], [], .1)[1]:
                        try:
                            data = data[os.write(fd, data):]
                        except BlockingIOError:
                            continue
        except OSError:
            pass
        finally:
            self.stopped.set()                 # however the writer ends, no sender is left waiting for room


def run(overrides: dict[str, Any] | None = None) -> int:
    wire = Stdio()
    server = Server(wire.send, overrides)
    buffer = b""
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        fd = sys.stdin.fileno()
        while not wire.stopped.is_set():
            if not select.select([fd], [], [], .1)[0]:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                if len(raw) > MAX_BYTES:
                    raise RpcError(-32600, "ACP message exceeds 16 MiB.")
                server.receive(raw)
            if len(buffer) > MAX_BYTES:
                raise RpcError(-32600, "ACP message exceeds 16 MiB.")
    except RpcError as exc:
        wire.send({"jsonrpc": "2.0", "id": None, "error": {"code": exc.code, "message": exc.message}})
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        with contextlib.suppress(KeyboardInterrupt):
            server.close()
        wire.done.set()
        wire.thread.join(6)
        signal.signal(signal.SIGTERM, previous)
    return 0
