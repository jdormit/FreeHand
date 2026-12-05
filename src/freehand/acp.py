"""`freehand acp`: Freehand as an Agent Client Protocol agent, for editors that speak ACP (agentclientprotocol.com).

The editor starts this process and talks JSON-RPC 2.0 over its standard input and output, one message per line. Each
ACP session is a Freehand session (the same directory under ~/.freehand/sessions, so the terminal and the browser open
it too), run by a control.Controller as the browser runs one. This module only translates: what the model sees is what
it sees anywhere else (the same prompt, one bash tool, the same first-message context), and nothing here asks the
editor for permission, since Freehand has no approval prompts.

What the editor sends in session/new (its MCP servers) is kept with the session and reached the way every MCP server
is, from bash with `freehand mcp`; their tools are never added to the model's.

Standard library only.
"""
from __future__ import annotations

import base64
import datetime
import json
import os
import re
import sys
import threading
import uuid
from pathlib import Path
from typing import IO, Any, Callable
from urllib.parse import unquote, urlparse

from freehand import __version__, mcp, session, ui, usercommands
from freehand.control import ControlError, Controller, history

PROTOCOL_VERSION = 1
LIST_PAGE = 100
# JSON-RPC and ACP error codes
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
AUTH_REQUIRED, NOT_FOUND = -32000, -32002
# How a Freehand turn ended, as an ACP stop reason; any other status is an error of the prompt request.
STOP_REASONS = {"replied": "end_turn", "done": "end_turn", "interrupted": "cancelled",
                "stopped_refusal": "refusal", "stopped_max_turns": "max_turn_requests"}


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code, self.data = code, data


def file_path(uri: str) -> str:
    """A file:// URI as a local path; any other URI as it is."""
    parsed = urlparse(uri)
    return unquote(parsed.path) if parsed.scheme == "file" else uri


def prompt_input(blocks: Any) -> tuple[str, list[tuple[str, bytes]]]:
    """An ACP prompt as Freehand's message: its text, and its images as (name, bytes). Files the editor attached are
    named by path (a link) or included with their text (an embedded resource), for the model to read as the person's
    message."""
    if not isinstance(blocks, list):
        raise RpcError(INVALID_PARAMS, "prompt must be a list of content blocks")
    texts: list[str] = []
    images: list[tuple[str, bytes]] = []
    for block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            texts.append(str(block.get("text") or ""))
        elif kind == "image":
            try:
                images.append((str(block.get("uri") or "image"), base64.b64decode(str(block.get("data") or ""))))
            except ValueError:
                raise RpcError(INVALID_PARAMS, "an image is not valid base64") from None
        elif kind == "resource_link":
            texts.append(f"[{block.get('name') or block.get('uri')}]({file_path(str(block.get('uri') or ''))})")
        elif kind == "resource":
            res = block.get("resource") if isinstance(block.get("resource"), dict) else {}
            where = file_path(str(res.get("uri") or ""))
            if "text" in res:
                texts.append(f"{where}:\n```\n{res['text']}\n```")
            elif str(res.get("mimeType") or "").startswith("image/"):
                try:
                    images.append((where, base64.b64decode(str(res.get("blob") or ""))))
                except ValueError:
                    raise RpcError(INVALID_PARAMS, "an image is not valid base64") from None
            else:
                texts.append(f"[{where}]({where})")
        else:
            raise RpcError(INVALID_PARAMS, f"content of type {kind!r} is not supported")
    # adjacent text blocks are the editor's pieces of one message (a mention between words): joined without a gap
    text = "".join(t if i == 0 or texts[i - 1].endswith((" ", "\n")) or t.startswith((" ", "\n")) else " " + t
                   for i, t in enumerate(texts))
    return text, images


def mcp_specs(servers: Any) -> dict[str, dict[str, Any]]:
    """The editor's MCP servers in Freehand's config shape. A name becomes one word, as `freehand mcp` takes it."""
    if not isinstance(servers, list):
        raise RpcError(INVALID_PARAMS, "mcpServers must be a list")
    out: dict[str, dict[str, Any]] = {}
    for s in servers:
        if not isinstance(s, dict) or not s.get("name"):
            raise RpcError(INVALID_PARAMS, "each MCP server needs a name")
        pairs = {str(p.get("name")): str(p.get("value") or "") for p in s.get("env") or s.get("headers") or []
                 if isinstance(p, dict) and p.get("name")}
        kind = s.get("type") or ("http" if s.get("url") else "stdio")
        if kind == "stdio" and s.get("command"):
            spec: dict[str, Any] = {"command": str(s["command"]), "args": [str(a) for a in s.get("args") or []]}
            if pairs:
                spec["env"] = pairs
        elif kind == "http" and s.get("url"):
            spec = {"url": str(s["url"])}
            if pairs:
                spec["headers"] = pairs
        else:
            raise RpcError(INVALID_PARAMS, f"MCP server {s['name']!r}: only stdio and http servers are supported")
        name = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(s["name"])).strip("-.") or "server"
        out[name] = spec
    return out


def iso(ts: Any) -> str | None:
    try:
        return datetime.datetime.fromtimestamp(float(ts), datetime.timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


class Session:
    """One ACP session: its Controller, and what of the turn the editor has been told."""

    def __init__(self, agent: Agent, controller: Controller) -> None:
        self.server, self.c, self.id = agent, controller, controller.dir.name
        self.lock = threading.Lock()
        self.message_id = ""
        self.tool: dict[str, Any] | None = None       # the bash command running: its id, command and output so far
        self.ended: dict[str, Any] | None = None      # the last turn_end of this prompt
        self.models: list[str] = []
        controller.listeners.append(self.on_event)

    def update(self, update: dict[str, Any]) -> None:
        self.server.notify("session/update", {"sessionId": self.id, "update": update})

    # ---- the Controller's events, as session updates ------------------------------------------------------------ #
    def on_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        with self.lock:
            if kind == "model_call":
                self.message_id = uuid.uuid4().hex
                self.usage()
            elif kind == "text" and event.get("delta"):
                self.update({"sessionUpdate": "agent_message_chunk", "messageId": self.message_id,
                             "content": {"type": "text", "text": event["delta"]}})
            elif kind == "reasoning" and event.get("delta"):
                self.update({"sessionUpdate": "agent_thought_chunk", "messageId": self.message_id,
                             "content": {"type": "text", "text": event["delta"]}})
            elif kind == "tool_start":
                self.start_tool(event.get("name"), event.get("args") if isinstance(event.get("args"), dict) else {})
            elif kind == "tool_output" and self.tool is not None:
                self.tool["output"] += str(event.get("delta") or "")
                self.update({"sessionUpdate": "tool_call_update", "toolCallId": self.tool["id"],
                             "content": self.tool_content(self.tool["command"], self.tool["output"])})
            elif kind == "tool_end" and self.tool is not None:
                self.end_tool(str(event.get("output") or ""), bool(event.get("ok")), str(event.get("status") or ""))
            elif kind == "turn_end":
                self.ended = event
                if self.tool is not None:                  # stopped while a command ran: it has no result
                    self.end_tool(self.tool["output"], False, "stopped")
                self.usage()
            elif kind == "title" and event.get("title"):
                self.update({"sessionUpdate": "session_info_update", "title": event["title"]})

    def start_tool(self, name: Any, args: dict[str, Any]) -> None:
        command = str(args.get("command") or "")
        description = " ".join(str(args.get("description") or "").split())
        first = next((ln.strip() for ln in command.splitlines() if ln.strip()), "")
        self.tool = {"id": uuid.uuid4().hex, "command": command, "output": ""}
        self.update({"sessionUpdate": "tool_call", "toolCallId": self.tool["id"],
                     "title": description or first[:160] or str(name or "tool"),
                     "kind": "execute" if name == "bash" else "other", "status": "in_progress", "rawInput": args,
                     "content": self.tool_content(command, "")})

    def end_tool(self, output: str, ok: bool, status: str) -> None:
        assert self.tool is not None
        self.update({"sessionUpdate": "tool_call_update", "toolCallId": self.tool["id"],
                     "status": "completed" if ok else "failed",
                     "content": self.tool_content(self.tool["command"], output, status),
                     "rawOutput": {"output": output, "status": status}})
        self.tool = None

    @staticmethod
    def tool_content(command: str, output: str, status: str = "") -> list[dict[str, Any]]:
        """The command and what it printed, as Markdown code blocks (a fence longer than any inside them)."""
        def block(text: str, lang: str = "") -> str:
            fence = "`" * max(3, max((len(r) for r in re.findall(r"`+", text)), default=0) + 1)
            return f"{fence}{lang}\n{text.rstrip(chr(10))}\n{fence}"
        parts = [block(command, "bash")] if command else []
        if output.strip():
            parts.append(block(output))
        if status:
            parts.append(status)
        return [{"type": "content", "content": {"type": "text", "text": "\n".join(parts)}}] if parts else []

    def usage(self) -> None:
        state = self.c.state()
        window = state.get("context_window")
        if not window:
            return                                         # the window is not known: ACP needs both numbers
        update: dict[str, Any] = {"sessionUpdate": "usage_update", "used": int(state.get("context_tokens") or 0),
                                  "size": int(window)}
        meta = self.c.agent.meta
        # on a ChatGPT plan the cost is an estimate at API prices, not what the person pays: left out
        if meta.get("cost_known", True) and meta.get("input_tokens") and meta.get("auth") != "chatgpt":
            update["cost"] = {"amount": round(float(meta.get("cost_usd") or 0), 6), "currency": "USD"}
        self.update(update)

    # ---- history, for session/load ------------------------------------------------------------------------------ #
    def replay(self) -> None:
        for e in history(self.c.dir):
            kind = e.get("type")
            if kind == "user" and (e.get("text") or "").strip():
                self.update({"sessionUpdate": "user_message_chunk", "messageId": uuid.uuid4().hex,
                             "content": {"type": "text", "text": e["text"]}})
            elif kind in ("assistant", "thought") and (e.get("text") or "").strip():
                self.update({"sessionUpdate": "agent_message_chunk" if kind == "assistant" else "agent_thought_chunk",
                             "messageId": uuid.uuid4().hex, "content": {"type": "text", "text": e["text"]}})
            elif kind == "tool":
                args = e.get("args") if isinstance(e.get("args"), dict) else {}
                self.start_tool(e.get("name"), args)
                self.end_tool(str(e.get("output") or ""), bool(e.get("ok")) and bool(e.get("done")),
                              str(e.get("status") or ""))

    # ---- what the editor can choose ----------------------------------------------------------------------------- #
    def config_options(self) -> list[dict[str, Any]]:
        cfg, pending = self.c.agent.cfg, self.c.pending
        model = str(pending.get("model") or cfg.get("model") or "")
        models = list(dict.fromkeys([model, *self.models])) if model else list(self.models)
        options = [{"id": "model", "name": "Model", "category": "model", "type": "select", "currentValue": model,
                    "options": [{"value": m, "name": m} for m in models]}]
        efforts = session.model_efforts(cfg, model)
        if efforts:
            effort = str(pending.get("reasoning_effort") or cfg.get("reasoning_effort") or "")
            if effort not in efforts:
                effort = str(session.fit_effort(effort, efforts))
            options.append({"id": "reasoning_effort", "name": "Reasoning effort", "category": "thought_level",
                            "type": "select", "currentValue": effort,
                            "options": [{"value": e, "name": ui.effort_label(e, efforts)} for e in efforts]})
        return options

    def find_models(self) -> None:
        """The models this connection offers: its saved list, or the service's (asked in the background, since that
        is a network call); the editor is told when the list changes."""
        def fetch() -> None:
            try:
                found = [m for m in ui.offered_models(self.c.agent.cfg) if isinstance(m, str) and m]
            except Exception:  # noqa: BLE001  (no key, no network: the current model is still offered)
                return
            if found and found != self.models and not self.c.closed:
                self.models = found
                self.update({"sessionUpdate": "config_option_update", "configOptions": self.config_options()})
        threading.Thread(target=fetch, name="freehand-acp-models", daemon=True).start()

    def trusted(self) -> bool:
        return self.c.agent.cfg.get("project_instructions", True) is not False

    def commands(self) -> list[dict[str, Any]]:
        return [{"name": cmd["name"], "description": cmd["description"] or cmd["name"]}
                for cmd in usercommands.available(self.c.cwd, self.trusted())]

    def announce(self) -> None:
        """After the session/new (or load) answer: the commands a `/` offers, and the models to choose from."""
        found = self.commands()
        if found:
            self.update({"sessionUpdate": "available_commands_update", "availableCommands": found})
        self.find_models()

    def close(self) -> None:
        self.c.interrupt()
        if self.c.worker is not None:
            self.c.worker.join(30)
        if self.on_event in self.c.listeners:
            self.c.listeners.remove(self.on_event)
        self.c.closed = True


class Agent:
    """The ACP connection: reads requests from *inp*, writes answers and notifications to *out*."""

    def __init__(self, inp: IO[bytes], out: IO[bytes]) -> None:
        self.inp, self.out = inp, out
        self.write_lock = threading.Lock()
        self.sessions: dict[str, Session] = {}
        self.sessions_lock = threading.Lock()
        self.initialized = False
        self.threads: list[threading.Thread] = []
        self.then: Callable[[], None] | None = None   # what a method sends once its answer has gone out

    # ---- the wire ----------------------------------------------------------------------------------------------- #
    def write(self, message: dict[str, Any]) -> None:
        line = json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self.write_lock:
            self.out.write(line.encode("utf-8"))
            self.out.flush()

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self.write({"method": method, "params": params})

    def answer(self, rid: Any, run: Callable[[], Any]) -> None:
        try:
            result = run()
        except RpcError as exc:
            self.write({"id": rid, "error": {"code": exc.code, "message": str(exc),
                                             **({"data": exc.data} if exc.data is not None else {})}})
        except Exception as exc:  # noqa: BLE001  (a bug here must not end the editor's connection)
            print(f"freehand acp: {exc!r}", file=sys.stderr)
            self.write({"id": rid, "error": {"code": INTERNAL_ERROR, "message": str(exc) or repr(exc)}})
        else:
            self.write({"id": rid, "result": result})
            then, self.then = self.then, None
            if then is not None:
                then()

    def serve(self) -> int:
        for raw in self.inp:
            if not raw.strip():
                continue
            try:
                message = json.loads(raw)
                if not isinstance(message, dict):
                    raise ValueError("not an object")
            except ValueError as exc:
                self.write({"id": None, "error": {"code": PARSE_ERROR, "message": f"not JSON: {exc}"}})
                continue
            self.dispatch(message)
        for s in list(self.sessions.values()):              # the editor went away: stop what still runs
            s.close()
        for t in self.threads:
            t.join(30)
        return 0

    def dispatch(self, message: dict[str, Any]) -> None:
        method, rid = message.get("method"), message.get("id")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        if not isinstance(method, str):
            return                                         # an answer to a request: this agent sends none
        if rid is None:                                    # a notification: no answer, whatever happens
            if method == "session/cancel":
                s = self.sessions.get(str(params.get("sessionId")))
                if s is not None:
                    s.c.interrupt()
            return
        if not self.initialized and method != "initialize":
            self.write({"id": rid, "error": {"code": INVALID_REQUEST, "message": "initialize first"}})
            return
        handler = {"initialize": self.initialize, "session/new": self.new_session, "session/load": self.load_session,
                   "session/resume": self.resume_session, "session/list": self.list_sessions,
                   "session/close": self.close_session, "session/prompt": self.prompt,
                   "session/set_config_option": self.set_config_option}.get(method)
        if handler is None:
            self.write({"id": rid, "error": {"code": METHOD_NOT_FOUND, "message": f"no method {method}"}})
            return
        if method == "session/prompt":                     # runs until the turn ends: cancel must still get through
            t = threading.Thread(target=self.answer, args=(rid, lambda: handler(params)), name="freehand-acp-prompt",
                                 daemon=True)
            self.threads = [x for x in self.threads if x.is_alive()] + [t]
            t.start()
        else:
            self.answer(rid, lambda: handler(params))

    # ---- methods ------------------------------------------------------------------------------------------------ #
    def initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        self.initialized = True
        return {"protocolVersion": PROTOCOL_VERSION,
                "agentCapabilities": {"loadSession": True,
                                      "promptCapabilities": {"image": True, "audio": False, "embeddedContext": True},
                                      "mcpCapabilities": {"http": True, "sse": False},
                                      "sessionCapabilities": {"list": {}, "close": {}, "resume": {}}},
                "agentInfo": {"name": "freehand", "title": "Freehand", "version": __version__},
                "authMethods": []}

    def session(self, params: dict[str, Any]) -> Session:
        s = self.sessions.get(str(params.get("sessionId")))
        if s is None:
            raise RpcError(NOT_FOUND, "no such session", {"sessionId": params.get("sessionId")})
        return s

    @staticmethod
    def folder(params: dict[str, Any]) -> Path:
        cwd = params.get("cwd")
        if not isinstance(cwd, str) or not os.path.isabs(cwd):
            raise RpcError(INVALID_PARAMS, "cwd must be an absolute path")
        path = Path(cwd)
        if not path.is_dir():
            raise RpcError(INVALID_PARAMS, f"{cwd} is not a folder")
        return path

    def open(self, d: Path, params: dict[str, Any]) -> Session:
        servers = mcp_specs(params.get("mcpServers") if "mcpServers" in params else [])
        mcp.save_session_servers(d, servers)                   # the editor names them again each time it opens one
        info = session.info(d)
        c = Controller(d, Path(info.get("cwd") or params.get("cwd") or d))
        problem = session.credentials_problem(c.agent.cfg)
        if problem:
            c.closed = True
            raise RpcError(AUTH_REQUIRED, problem)
        s = Session(self, c)
        with self.sessions_lock:
            old = self.sessions.pop(s.id, None)
            self.sessions[s.id] = s
        if old is not None:
            old.close()
        return s

    def new_session(self, params: dict[str, Any]) -> dict[str, Any]:
        cwd = self.folder(params)
        mcp_specs(params.get("mcpServers", []))                # refused before a session is made for them
        # A folder the person has not said they trust keeps its AGENTS.md and skills out, as everywhere else;
        # `freehand` in a terminal there asks once.
        d = session.create(cwd, interactive=True)
        s = self.open(d, params)
        self.then = s.announce                                 # after the answer, which names the session
        return {"sessionId": s.id, "configOptions": s.config_options()}

    def stored(self, params: dict[str, Any]) -> Path:
        sid = str(params.get("sessionId") or "")
        d = session.sessions_dir() / sid
        if not sid or "/" in sid or sid.startswith(".") or not (d / "session.json").is_file():
            raise RpcError(NOT_FOUND, "no such session", {"sessionId": sid})
        return d

    def load_session(self, params: dict[str, Any]) -> dict[str, Any]:
        self.folder(params)
        s = self.open(self.stored(params), params)
        with s.lock:
            s.replay()                                         # all of it before the answer, as ACP has it
        self.then = s.announce
        return {"configOptions": s.config_options()}

    def resume_session(self, params: dict[str, Any]) -> dict[str, Any]:
        self.folder(params)
        s = self.open(self.stored(params), params)
        self.then = s.announce
        return {"configOptions": s.config_options()}

    def list_sessions(self, params: dict[str, Any]) -> dict[str, Any]:
        cwd = params.get("cwd")
        found = [x for x in session.all_sessions() if not cwd or x.get("cwd") == cwd]
        try:
            start = int(params.get("cursor") or 0)
        except ValueError:
            raise RpcError(INVALID_PARAMS, "invalid cursor") from None
        if start < 0 or start > len(found):
            raise RpcError(INVALID_PARAMS, "invalid cursor")
        page = found[start:start + LIST_PAGE]
        out: dict[str, Any] = {"sessions": [
            {"sessionId": x["id"], "cwd": x.get("cwd") or "",
             **({"title": x["title"]} if x.get("title") else {}),
             **({"updatedAt": iso(x.get("asked"))} if iso(x.get("asked")) else {})} for x in page]}
        if start + LIST_PAGE < len(found):
            out["nextCursor"] = str(start + LIST_PAGE)
        return out

    def close_session(self, params: dict[str, Any]) -> dict[str, Any]:
        with self.sessions_lock:
            s = self.sessions.pop(str(params.get("sessionId")), None)
        if s is not None:
            s.close()
        return {}

    def set_config_option(self, params: dict[str, Any]) -> dict[str, Any]:
        s = self.session(params)
        key, value = params.get("configId"), params.get("value")
        option = next((o for o in s.config_options() if o["id"] == key), None)
        if option is None:
            raise RpcError(INVALID_PARAMS, f"no option {key!r}")
        if value not in [o["value"] for o in option["options"]]:
            raise RpcError(INVALID_PARAMS, f"{value!r} is not one of the choices for {key}")
        try:
            s.c.configure(str(key), value)                     # while a turn runs: set once it is over
        except ControlError as exc:
            raise RpcError(INVALID_PARAMS, str(exc)) from None
        if key == "model":                                     # the efforts are the new model's
            efforts = session.model_efforts(s.c.agent.cfg, str(value))
            effort = s.c.pending.get("reasoning_effort") or s.c.agent.cfg.get("reasoning_effort")
            if efforts and effort not in efforts:
                s.c.configure("reasoning_effort", session.fit_effort(effort, efforts))
        return {"configOptions": s.config_options()}

    def prompt(self, params: dict[str, Any]) -> dict[str, Any]:
        s = self.session(params)
        text, images = prompt_input(params.get("prompt"))
        if text.lstrip().startswith("/"):                      # `/review this`: the text the command stands for
            text = usercommands.expand(s.c.cwd, text, s.trusted()) or text
        with s.c.lock:
            if s.c.busy:
                raise RpcError(INVALID_REQUEST, "the model is still working on the previous prompt")
            s.ended = None
        try:
            s.c.send(text, images)
        except ControlError as exc:
            raise RpcError(INTERNAL_ERROR, str(exc)) from None
        if s.c.worker is not None:
            s.c.worker.join()
        ended = s.ended or {"status": "error", "summary": "the turn ended without a result"}
        reason = STOP_REASONS.get(str(ended.get("status")))
        if reason is None:
            raise RpcError(INTERNAL_ERROR, str(ended.get("summary") or ended.get("status")))
        return {"stopReason": reason}


def main() -> int:
    """Serve ACP on this process's standard input and output. Whatever else would print to standard output (this
    process, or a program it starts) goes to standard error instead: the editor reads only protocol messages there."""
    proto = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    return Agent(sys.stdin.buffer, proto).serve()
