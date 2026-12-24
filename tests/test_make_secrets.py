"""The helper for the Google sign-in secrets. All values here are made up."""

from __future__ import annotations

import tomllib

import pytest

from scripts import make_secrets
from scripts.make_secrets import SecretsError, build_block, check_block

CLIENT_ID = "123-fake.apps.googleusercontent.com"
CLIENT_SECRET = "fake-client-secret"


@pytest.fixture
def clipboard(monkeypatch):
    """A stand-in clipboard, so that a test never replaces the real one."""
    box = {}

    class Result:
        stdout = b""

    def run(command, input=None, **_):
        result = Result()
        if input is None:
            result.stdout = box.get("override", box.get("text", b"")) + b"\r\n"
        else:
            box["text"] = input
        return result

    monkeypatch.setattr(make_secrets, "clipboard_commands", lambda: (["write"], ["read"]))
    monkeypatch.setattr(make_secrets.subprocess, "run", run)
    return box


def answer(monkeypatch, url, client_id=CLIENT_ID, secret=CLIENT_SECRET):
    answers = iter([url, client_id])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(make_secrets.getpass, "getpass", lambda _: secret)


def test_block_has_six_lines_and_cleaned_values():
    block = build_block(' "https://my-app.streamlit.app/" ', f" '{CLIENT_ID}' ", f'“{CLIENT_SECRET}”\n')
    lines = block.split("\n")
    assert lines[0] == "[auth]"
    assert [line.split(" = ")[0] for line in lines[1:]] == list(make_secrets.KEYS)
    auth = tomllib.loads(block)["auth"]
    assert auth["redirect_uri"] == "https://my-app.streamlit.app/oauth2callback"
    assert (auth["client_id"], auth["client_secret"]) == (CLIENT_ID, CLIENT_SECRET)
    assert auth["server_metadata_url"] == make_secrets.METADATA_URL
    assert len(auth["cookie_secret"]) == 64


def test_cookie_secret_is_new_every_time():
    assert build_block("https://a.app", CLIENT_ID, "x") != build_block("https://a.app", CLIENT_ID, "x")


@pytest.mark.parametrize("url, client_id, secret", [
    ("", CLIENT_ID, "x"),
    ("my-app.streamlit.app", CLIENT_ID, "x"),
    ("http://my-app.streamlit.app", CLIENT_ID, "x"),
    ("https://my-app.streamlit.app/privacy", CLIENT_ID, "x"),
    ("https://my-app.streamlit.app", "wrong", "x"),
    ("https://my-app.streamlit.app", CLIENT_ID, "  "),
    ("https://my-app.streamlit.app", CLIENT_ID, 'a"b'),
    ("https://my-app.streamlit.app", CLIENT_ID, "a\nb"),
    ("https://my-app.streamlit.app", CLIENT_ID, "\x16"),
    ("https://my-app.streamlit.app", CLIENT_ID, CLIENT_ID),
])
def test_bad_values_are_refused(url, client_id, secret):
    with pytest.raises(SecretsError):
        build_block(url, client_id, secret)


def test_a_block_pasted_twice_is_not_valid():
    block = build_block("https://my-app.streamlit.app", CLIENT_ID, CLIENT_SECRET)
    with pytest.raises(SecretsError, match="not valid TOML"):
        check_block(f"{block}\n{block}")


def test_only_the_redirect_uri_is_shown(monkeypatch, capsys, clipboard):
    answer(monkeypatch, "https://my-app.streamlit.app/")
    monkeypatch.setattr(make_secrets.os, "linesep", "\r\n")
    assert make_secrets.main() == 0
    text = capsys.readouterr()
    assert text.err == ""
    assert text.out.splitlines() == [
        "Valid TOML, copied to clipboard",
        "Redirect URI: https://my-app.streamlit.app/oauth2callback",
    ]
    assert clipboard["text"].count(b"\r\n") == 5


def test_a_clipboard_that_did_not_change_is_noticed(monkeypatch, capsys, clipboard):
    answer(monkeypatch, "https://my-app.streamlit.app")
    clipboard["override"] = build_block("https://old.app", CLIENT_ID, "old").encode()
    assert make_secrets.main() == 1
    text = capsys.readouterr()
    assert "something else" in text.err and CLIENT_SECRET not in text.out + text.err


def test_a_terminal_that_shows_the_secret_is_refused(monkeypatch, capsys, clipboard):
    answer(monkeypatch, "https://my-app.streamlit.app")

    def visible(_):
        make_secrets.warnings.warn("echo", make_secrets.getpass.GetPassWarning)
        return CLIENT_SECRET

    monkeypatch.setattr(make_secrets.getpass, "getpass", visible)
    assert make_secrets.main() == 1
    assert "cannot hide" in capsys.readouterr().err and not clipboard
