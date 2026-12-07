"""Claude sign-in and subscription requests, without calling Anthropic."""
from __future__ import annotations

import hashlib
import io
import json
import stat
import sys
import time
import urllib.error
import urllib.parse

import pytest

from fake_providers import FakeAnthropic, text, tool_use
from fakes import expected_prompt, make_session, meta
from freehand import cli, connections, session, ui
from freehand.runtime import agent, auth, providers


@pytest.fixture
def token_endpoint(monkeypatch):
    calls = []
    replies = []

    class Opener:
        def open(self, request, timeout):
            assert request.full_url == auth.CLAUDE_TOKEN_URL and timeout == 60
            assert request.get_method() == "POST" and request.get_header("Content-type") == "application/json"
            assert request.get_header("User-agent") == "Freehand"
            calls.append(json.loads(request.data))
            result = replies.pop(0)
            if isinstance(result, int):
                raise urllib.error.HTTPError(request.full_url, result, "Bad request", {},
                                             io.BytesIO(b'{"error":"invalid_grant"}'))
            return io.BytesIO(json.dumps(result).encode())

    def build_opener(*handlers):
        assert len(handlers) == 1 and issubclass(handlers[0], urllib.request.HTTPRedirectHandler)
        assert handlers[0]().redirect_request(None, None, 307, "", {}, "https://elsewhere.test") is None
        return Opener()

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    return calls, replies


def token_pair(number):
    return {"access_token": f"fake-access-{number}", "refresh_token": f"fake-refresh-{number}", "expires_in": 3600}


def save_expiring_login(store, *, expires_at=0):
    record = {k: v for k, v in token_pair(1).items() if k != "expires_in"}
    store.save({**store.load(), "claude": {**record, "expires_at": expires_at}})


def test_claude_cli_exchanges_code_and_owns_its_tokens(token_endpoint, isolated_home, monkeypatch, capsys):
    calls, replies = token_endpoint
    replies.extend([token_pair(1), token_pair(2), 400])
    store = auth.Store()
    store.set_api_key("ANTHROPIC_API_KEY", "fake-api-key")
    secrets = iter(["private-verifier", "pending-state"])
    monkeypatch.setattr(auth.secrets, "token_urlsafe", lambda n: next(secrets))
    monkeypatch.setattr(sys, "stdin", io.StringIO("fake-code#pending-state\n"))
    assert cli.main(["login", "claude", "--default", "--no-browser"]) == 0
    printed = capsys.readouterr().out
    link = urllib.parse.urlsplit(next(line for line in printed.splitlines() if line.startswith("https://")))
    assert (link.netloc, link.path) == ("claude.ai", "/oauth/authorize")
    q = urllib.parse.parse_qs(link.query)
    assert q["state"] == ["pending-state"] and q["code_challenge_method"] == ["S256"]
    assert q["code_challenge"] == [auth.b64url(hashlib.sha256(b"private-verifier").digest())]
    assert q["redirect_uri"] == [auth.CLAUDE_CALLBACK]
    assert set(q["scope"][0].split()) == {"user:profile", "user:inference", "user:sessions:claude_code"}
    assert calls == [{"grant_type": "authorization_code", "client_id": auth.CLAUDE_CLIENT_ID,
                      "code": "fake-code", "state": "pending-state", "code_verifier": "private-verifier",
                      "redirect_uri": auth.CLAUDE_CALLBACK}]
    assert "fake-code" not in printed and "fake-access" not in printed and "private-verifier" not in printed
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    cfg = session.new_config(isolated_home, interactive=False)
    assert cfg["provider"] == "anthropic" and cfg["auth"] == "claude"
    assert connections.credential(cfg)["source"] == "sign-in"
    assert session.credentials_problem(cfg) is None
    assert store.claude_access_token() == "fake-access-1" and len(calls) == 1
    assert cli.main(["status"]) == 0
    status = capsys.readouterr().out
    assert "Signed in with Claude" in status and "fake-access" not in status and "fake-refresh" not in status

    save_expiring_login(store)
    assert store.claude_access_token() == "fake-access-2"
    assert calls[-1] == {"grant_type": "refresh_token", "client_id": auth.CLAUDE_CLIENT_ID,
                         "refresh_token": "fake-refresh-1"}
    assert store.load()["claude"]["refresh_token"] == "fake-refresh-2"
    with pytest.raises(auth.NeedLogin, match="freehand login claude"):
        store.claude_access_token(force_refresh=True)
    assert not store.has_claude_login() and store.api_keys() == {"ANTHROPIC_API_KEY": "fake-api-key"}

    save_expiring_login(store)
    assert cli.main(["logout", "claude"]) == 0
    assert not store.has_claude_login() and store.api_keys() == {"ANTHROPIC_API_KEY": "fake-api-key"}


def test_claude_rejects_mismatched_state_without_replacing_existing_login(token_endpoint, isolated_home):
    calls, _ = token_endpoint
    store = auth.Store()
    save_expiring_login(store)
    with pytest.raises(auth.AuthError, match="state did not match"):
        auth.login_claude(store, lambda: "fake-code#wrong-state", notify=lambda text: None)
    assert not calls
    assert store.load()["claude"]["refresh_token"] == "fake-refresh-1"


def test_claude_messages_refresh_after_401_and_leave_prompt_and_tools_intact(tmp_path, monkeypatch, token_endpoint):
    calls, replies = token_endpoint
    replies.append(token_pair(2))
    save_expiring_login(auth.Store(), expires_at=time.time() + 3600)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-api-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    srv = FakeAnthropic([("error", 401, {"error": {"type": "authentication_error", "message": "Expired"}}),
                         [tool_use("bash", 1, command="echo hi")], [text("printed hi")]])
    try:
        monkeypatch.setattr(providers.Anthropic, "api_base", srv.url)
        h = make_session(tmp_path, srv.url, provider="anthropic", model="claude-opus-5-5", auth="claude")
        assert agent.Agent(h).run() == 0
    finally:
        srv.close()
    assert len(calls) == 1 and calls[0]["refresh_token"] == "fake-refresh-1"
    assert [h["authorization"] for h in srv.headers] == ["Bearer fake-access-1", "Bearer fake-access-2",
                                                         "Bearer fake-access-2"]
    assert all("x-api-key" not in h and "anthropic-beta" not in h for h in srv.headers)
    body = srv.requests[1]
    assert body["system"] == [{"type": "text", "text": providers.CLAUDE_BILLING},
                              {"type": "text", "text": expected_prompt(h, "an image block")}]
    assert [tool["name"] for tool in body["tools"]] == ["bash"]
    assert srv.requests[2]["messages"][1]["content"][0]["name"] == "bash"
    assert meta(h)["auth"] == "claude"
    run = agent.Agent(h)
    run.load_config()
    run.cfg.update(auth="api_key", api_key_env="ANTHROPIC_API_KEY")
    assert run.credentials() == ("fake-api-key", "api_key")


@pytest.mark.parametrize("setting", [{"api_base": "https://gateway.test"}, {"gateway": {"api_base": "https://a.test"}},
                                      {"provider": "openai-responses"}])
def test_claude_token_never_leaves_official_route(tmp_path, monkeypatch, setting):
    def unexpected(*args, **kwargs):
        pytest.fail("Unsafe route tried to retrieve the subscription token")

    monkeypatch.setattr(auth.Store, "claude_access_token", unexpected)
    run = agent.Agent(tmp_path)
    run.cfg.update(provider="anthropic", api_base=providers.Anthropic.api_base, auth="claude")
    run.cfg.update(setting)
    assert session.credentials_problem(run.cfg) == providers.CLAUDE_ENDPOINT_ERROR
    with pytest.raises(auth.NeedLogin, match="official Messages endpoint"):
        run.credentials()


def test_claude_flag_overrides_a_gateway_without_changing_defaults(tmp_path, monkeypatch):
    session.save_setting("gateway", {"api_base": "https://proxy.test"})
    captured = {}

    def run_interactive(cwd, args, overrides):
        captured.update(session.new_config(cwd, interactive=True, overrides=overrides))
        return 0

    monkeypatch.setattr(cli, "run_interactive", run_interactive)
    assert cli.main(["--claude-subscription"]) == 0
    assert captured["auth"] == "claude" and captured["api_base"] == providers.Anthropic.api_base
    assert captured["gateway"] is None and session.gateway()["api_base"] == "https://proxy.test"
    assert cli.main(["--claude-subscription", "--api-base", "https://proxy.test"]) == 2
    with pytest.raises(connections.DiscoveryGuidance, match="freehand login claude"):
        ui._fetch_models(captured)
