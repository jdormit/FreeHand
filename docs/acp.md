# ACP: Freehand in an editor or another client

`freehand acp` exposes Freehand over the stable [Agent Client Protocol v1](https://agentclientprotocol.com/).
The client starts a local process and exchanges newline-delimited JSON-RPC on stdin/stdout. This is not a network
server. stdout is reserved for the protocol; diagnostics go to stderr.

## Start here

Install Freehand and sign in from a terminal first:

```bash
freehand login                     # or any provider login described in usage.md
command -v freehand                # use this absolute path in your client's configuration
```

The agent uses the same credentials, provider settings and sessions as the terminal and browser interfaces. It does
not require a particular model provider. There is no interactive login over ACP; if credentials are missing, the
prompt fails with instructions to run `freehand login`.

Set defaults through Freehand's normal configuration, or put per-process overrides **before** `acp`:

```bash
freehand --provider openai-chat --api-base http://localhost:8000/v1 --model local-model acp
```

Overrides apply to new sessions, not to global defaults or the configuration of a loaded session. To change the model or
reasoning effort of a session, use the client's session options (see below). Clients launched outside a terminal may
have a different `PATH` and environment; use an absolute executable path and arrange for any required API-key
environment variable to be inherited. Do not put keys in command-line arguments.

### Zed

In **Agent Settings → External Agents → Add Agent → Add Custom Agent**, add this to your Zed settings, replacing
`/absolute/path/to/freehand` with the result of `command -v freehand`:

```json
{
  "agent_servers": {
    "Freehand": {
      "type": "custom",
      "command": "/absolute/path/to/freehand",
      "args": ["acp"],
      "env": {}
    }
  }
}
```

Start a Freehand thread from the Agent Panel. See Zed's
[external-agent documentation](https://zed.dev/docs/ai/external-agents#custom-agents) for its current configuration UI.

### JetBrains AI Assistant

Open AI Chat's agent configuration (`acp.json`) and add a custom agent:

```json
{
  "agent_servers": {
    "Freehand": {
      "command": "/absolute/path/to/freehand",
      "args": ["acp"],
      "env": {}
    }
  }
}
```

Select Freehand in AI Chat. JetBrains can expose its IDE MCP server and user-configured MCP servers to agents; enable
only the ones you intend to use. See the
[JetBrains ACP documentation](https://www.jetbrains.com/help/ai-assistant/acp.html) for the relevant settings.
These snippets follow the clients' documented format; see **Verification** below for what
has actually been tested.

### Browser and other hosts

A host such as Chrome ACP or OpenBot can launch the same command and supply its tools through `mcpServers` in
`session/new` or `session/load`. A browser extension generally needs its own local bridge to start a stdio process;
`freehand acp` is not a WebSocket endpoint and does not itself provide browser-control tools. This is distinct from
`freehand web`, which displays Freehand's own browser interface.

## Supported protocol surface

- `initialize`: negotiates protocol version 1 and declares only implemented capabilities.
- `session/new`: creates a normal Freehand session in an existing absolute `cwd`.
- `session/prompt`: streams assistant text, reasoning when provided by the model, tool starts, running command output
  and final tool status. The result reports the turn's stop reason. Invalid or unsupported content is rejected.
  A retry notice separates restarted model output; already-streamed partial text cannot be retracted over ACP.
- `session/cancel`: stops the model request and running command, including an active session MCP request. The original
  prompt resolves as `cancelled` after turn cleanup. A later prompt can continue the session.
- `session/load`: uses an exact Freehand session ID, replays saved messages and tools, and binds the client's current
  MCP servers. The supplied `cwd` must match the saved working directory. History is replayed, not re-executed.
- `session/resume`: like `session/load`, without replaying the history.
- A session whose turn another Freehand process is running (the terminal, the browser, `freehand -p`) can be loaded:
  the client gets that turn's messages and finished commands as they happen. A prompt is refused with `-32000` until
  the turn ends. A session another ACP client has open loads read-only: what that client does is shown, and prompts
  are refused with `-32000` for as long as the connection lasts.
- `session/list`: saved sessions, the most recently used first, 100 at a time (`nextCursor`); only those in `cwd`
  when it is given.
- `session/close`: cancels the session's prompts and releases it, as closing the connection does for all of them.
- `session/set_config_option`: the session's options, returned by `session/new` and `session/load` and updated with
  `config_option_update`. **Model** lists the models of the session's connection and of your other saved
  connections; picking another connection's model moves the session to it, as `/model` does in the terminal.
  A model ID that is not listed is accepted too, for a client that lets you type one.
  **Reasoning effort** lists the efforts the model takes. A change made during a turn applies when the turn ends.
  **Trust this folder** is offered until the first prompt of a new session; see **Trust and permissions**.
- `usage_update`: how full the context window is, at each model call and turn end, when `context_window` is known;
  with the session's cost in USD when its prices are known (not on a ChatGPT plan, where it would be an estimate).
- `session_info_update`: the session's title, once Freehand names it after the first exchange (unless
  `session_titles` is `off`).
- `available_commands_update`: Freehand's commands, your command files and skills, sent when a session opens and
  when its trust changes. A prompt starting with `/name` is expanded as in the terminal.
- `_session/steering` (an extension, announced as `_meta.steering` by `initialize`, which agent-shell uses): the
  prompt joins the running turn and the model reads it at its next step. With no turn running the result is
  `promptRequired` when the request's `_meta.steering.idleBehavior` asks for that, and `failed` otherwise.

Text, resource links, embedded UTF-8 resources and supported images are accepted. Resource links are passed to the
model as references; the adapter does not fetch arbitrary URLs. Binary resources other than supported images and
audio are not supported. Image handling reuses Freehand's existing PNG/JPEG/GIF/WebP support, with up to eight images
per prompt; the selected model must also support images.

Different sessions can run concurrently in one process. A prompt sent while another runs in the same session waits for
it and then runs as its own turn, with its own response; `session/cancel` also cancels the prompts waiting. One ACP
process owns each session's client MCP binding at a time. Closing the connection cancels active turns and releases its
MCP resources; saved history remains on disk.

There is no fork API, remote transport, v2 preview, client filesystem/terminal delegation, or ACP
permission-request mechanism. Commands run locally via Freehand's existing bash tool. `session/list` and
`freehand sessions --all` list the saved session IDs.

## Session MCP

Clients may supply **stdio** servers (`name`, `command`, `args`, `env`) and **Streamable HTTP** servers (`type: "http"`,
`name`, `url`, `headers`). `env` and `headers` are arrays of `{ "name": "...", "value": "..." }` pairs, including when
empty. HTTP responses can be JSON or SSE; the deprecated standalone SSE transport is not supported. Loopback HTTP
URLs are allowed, so a host can expose local tools without publishing a server on the network.

- Client servers belong only to that session, alongside configured global servers. Duplicate names and collisions
  with global server names are rejected. Names use letters, digits, underscore, dot or hyphen, begin with a letter or
  digit and are at most 128 characters.
- The model sees the server names and uses the existing `freehand mcp tools/call` commands through bash. No MCP schemas
  become model tools. On load, the next prompt refreshes the model-visible list without altering the system prompt.
- Client-provided environment values and HTTP headers are literal, not expanded from `${VARIABLE}` on the agent host.
- Live MCP connections and stdio processes are reused within the session, never shared across sessions. Calls to the
  same server are serialized by rejecting overlapping calls as busy, rather than queueing work after cancellation.
- Credentials and connection specifications stay in memory and private pipes. Only names, removed-name markers and
  a private local socket address are persisted. Transport failures are sanitized, not echoed with their headers or
  URLs. Tool results are still ordinary model input and history: a server that returns a secret exposes that secret.
- Reconnecting requires fresh `mcpServers`; old URLs, environment values and headers are not restored from history.
  Removed, missing and disconnected bindings fail closed rather than falling back to a same-named global server.
  `freehand mcp add/remove` still explicitly edits global configuration.

Limits: 16 MiB per incoming ACP frame, 64 open sessions per process, 64 client MCP servers per session, and a maximum
120-second wait per session MCP call. Output buffering is bounded; a client that stops reading is disconnected
rather than allowed to hold the agent indefinitely. Command output uses the existing controller's display limit.

## Trust and permissions

**ACP is an integration, not a sandbox or approval layer.** Freehand still executes commands with the user's file,
network and credential access, without asking for ACP permission. Do not assume an editor's approval UI protects
these commands. Client-supplied stdio MCP servers execute code as the same user; use only trusted clients and servers.
Session isolation prevents accidental configuration crossover, not access by another process running as you.

Opening an ACP session does not automatically trust its project. Existing Freehand project-trust decisions determine
whether project instructions and skills are included, exactly as with other session entry points; a folder you have
not decided about is treated as untrusted. To decide over ACP:

- A client that supports elicitation forms (`clientCapabilities.elicitation.form`) is asked during `session/new`, as
  the terminal asks. Declining leaves the folder undecided.
- The **Trust this folder** session option records the decision before the first prompt.

Either way the answer is recorded for the folder, as the terminal's is. See [security.md](security.md).

Freehand supports macOS and Linux, and Windows through WSL. In WSL the agent, `cwd`, command paths and loopback MCP
endpoint must be reachable from the same environment; a Windows host's `127.0.0.1` is not necessarily the agent's.
Native Windows execution is not added by this adapter.

## Verification

Offline subprocess tests run the actual `freehand acp` entry point against fake model and MCP servers: streaming,
file writes, cancellation during model wait/stream/commands, restart/load, session MCP isolation, HTTP authentication
and SSE responses, endpoint replacement, malformed input, slow clients and resource cleanup. No real model API or
personal Freehand home is used.

For an independent check with the official Python SDK (optional, pinned, not a production dependency):

```bash
uv run --no-sync --with agent-client-protocol==0.8.1 python tests/acp_sdk_smoke.py
```

This exercises initialization, a prompt, tool updates, actual long-command cancellation, process restart, history
load and another prompt. It does not skip cancellation and is not ACP certification.

The initial implementation was verified locally on macOS with these tests and the SDK check. **Interactive Zed,
JetBrains, Chrome ACP/OpenBot and WSL acceptance remain unverified.** Before claiming a particular client works, use
a clean temporary `FREEHAND_HOME` and demo project to check new → edit → running output → stop → load → continue,
plus an actual host-injected tool call where supported. Never capture screenshots from a personal Freehand home.
