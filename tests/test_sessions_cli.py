import fcntl
import json

from freehand import cli, session


def listed(capsys):
    assert cli.main(["sessions", "list", "--all", "--json"]) == 0
    return {r["id"]: r for r in json.loads(capsys.readouterr().out)}


def started(tmp_path, title="Fix the parser"):
    d = session.create(tmp_path, interactive=True)
    (d / "messages.json").write_text(json.dumps([{"items": 0, "text": "hi", "time": 1.0}]), encoding="utf-8")
    (d / ".state").mkdir(exist_ok=True)
    (d / ".state" / "meta.json").write_text(json.dumps({"turn": 3, "status": "idle", "cost_usd": 0.5}),
                                            encoding="utf-8")
    session.set_title(d, title)
    return d


def test_the_json_list_says_whether_a_turn_runs_now(tmp_path, capsys):
    d = started(tmp_path)
    row = listed(capsys)[d.name]
    assert row["title"] == "Fix the parser" and row["turns"] == 3 and row["cost_usd"] == 0.5
    assert row["project"] == str(tmp_path.resolve()) and row["status"] == "idle" and row["running"] is False
    with open(d / ".state" / "session.lock", "a+") as f:            # what a turn in another process holds
        fcntl.flock(f, fcntl.LOCK_EX)
        assert listed(capsys)[d.name]["running"] is True
    assert listed(capsys)[d.name]["running"] is False


def test_sessions_are_renamed_pinned_archived_and_trashed_from_the_command_line(tmp_path, capsys):
    d = started(tmp_path)
    assert cli.main(["sessions", "rename", d.name, "--title", "  Parser fix "]) == 0
    assert cli.main(["sessions", "pin", d.name]) == 0
    row = listed(capsys)[d.name]
    assert row["title"] == "Parser fix" and row["pinned"] and not row["archived"]
    assert cli.main(["sessions", "archive", d.name]) == 0
    row = listed(capsys)[d.name]
    assert row["archived"] and not row["pinned"]
    assert cli.main(["sessions", "unarchive", d.name]) == 0 and not listed(capsys)[d.name]["archived"]
    assert cli.main(["sessions", "rename", d.name]) == 1
    with open(d / ".state" / "session.lock", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert cli.main(["sessions", "trash", d.name]) == 1 and d.exists()
    assert cli.main(["sessions", "trash", d.name]) == 0 and not d.exists()
    assert "Moved" in capsys.readouterr().out
    assert d.name not in listed(capsys)
