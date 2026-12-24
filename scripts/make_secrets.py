"""Build the [auth] block for Google sign-in and copy it to the clipboard.

Run it yourself in a terminal:  python scripts/make_secrets.py
The client secret stays hidden while you type. Nothing is shown or saved to disk.
"""

from __future__ import annotations

import getpass
import os
import secrets
import shutil
import subprocess
import sys
import tomllib
import warnings
from urllib.parse import urlsplit

METADATA_URL = "https://accounts.google.com/.well-known/openid-configuration"
CALLBACK = "/oauth2callback"
KEYS = ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url")

POWERSHELL = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]


class SecretsError(Exception):
    """A problem to show to the user. The message never contains a secret."""


def clean(value: str) -> str:
    """Remove the spaces and quotes that often come along when copying."""
    return value.strip(" \t\r\n\"'“”‘’")


def check_value(name: str, value: str) -> str:
    """Refuse values that are empty or could break the TOML format."""
    if not value:
        raise SecretsError(f"The {name} is empty.")
    if not all("!" <= letter <= "~" for letter in value) or '"' in value or "\\" in value:
        raise SecretsError(
            f"The {name} contains a space or a character that does not belong there. "
            "Copy it again. If Ctrl+V does not paste here, use a right-click."
        )
    return value


def clean_app_url(value: str) -> str:
    """The address of the app without a slash at the end."""
    url = check_value("app URL", clean(value)).rstrip("/").removesuffix(CALLBACK).rstrip("/")
    parts = urlsplit(url)
    local = parts.scheme == "http" and parts.hostname == "localhost"
    if not (parts.scheme == "https" or local) or not parts.hostname:
        raise SecretsError("The app URL must look like https://your-app.streamlit.app")
    if parts.path or parts.query or parts.fragment:
        raise SecretsError("Use only the start of the app URL, without a page name.")
    return url


def build_block(app_url: str, client_id: str, client_secret: str) -> str:
    """The six lines for the Secrets box, with a new cookie secret."""
    client_id = check_value("client ID", clean(client_id))
    client_secret = check_value("client secret", clean(client_secret))
    if not client_id.endswith(".apps.googleusercontent.com"):
        raise SecretsError("The client ID must end with .apps.googleusercontent.com")
    if client_secret.endswith(".apps.googleusercontent.com"):
        raise SecretsError("That is the client ID, not the client secret.")
    values = {
        "redirect_uri": clean_app_url(app_url) + CALLBACK,
        "cookie_secret": secrets.token_hex(32),
        "client_id": client_id,
        "client_secret": client_secret,
        "server_metadata_url": METADATA_URL,
    }
    block = "\n".join(["[auth]", *(f'{key} = "{values[key]}"' for key in KEYS)])
    check_block(block)
    return block


def check_block(block: str) -> None:
    """Make sure that the text is valid TOML with exactly the keys we need."""
    try:
        data = tomllib.loads(block)
    except tomllib.TOMLDecodeError:
        raise SecretsError("The block is not valid TOML.") from None
    auth = data.get("auth")
    if list(data) != ["auth"] or not isinstance(auth, dict) or set(auth) != set(KEYS):
        raise SecretsError("The block does not have the right keys.")
    if not all(isinstance(value, str) and value.strip() for value in auth.values()):
        raise SecretsError("One of the values is empty.")


def clipboard_commands() -> tuple[list[str], list[str]]:
    """Commands that write to and read from the clipboard on this computer."""
    if sys.platform == "win32":
        return ["clip"], [*POWERSHELL, "Get-Clipboard -Raw"]
    if sys.platform == "darwin":
        return ["pbcopy"], ["pbpaste"]
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
        return ["wl-copy"], ["wl-paste", "--no-newline"]
    if shutil.which("xclip"):
        base = ["xclip", "-selection", "clipboard"]
        return [*base, "-in"], [*base, "-out"]
    raise SecretsError("No clipboard program found. Install xclip or wl-clipboard.")


def copy_and_check(block: str) -> None:
    """Copy the block, then read it back and check it again."""
    write, read = clipboard_commands()
    text = block.replace("\n", os.linesep)
    try:
        # xclip and wl-copy stay in the background, so do not wait for their output.
        subprocess.run(
            write, input=text.encode("ascii"), check=True, timeout=20,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        result = subprocess.run(
            read, check=True, timeout=20, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.SubprocessError):
        raise SecretsError("The clipboard could not be used. Try again.") from None
    copied = result.stdout.decode("utf-8", "replace").replace("\r\n", "\n").strip()
    if copied != block:
        raise SecretsError("The clipboard holds something else. Try again.")
    check_block(copied)


def ask_hidden(question: str) -> str:
    """Ask without showing the answer. Stop if this terminal cannot hide it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass(question)
        except getpass.GetPassWarning:
            raise SecretsError("This terminal cannot hide the secret. Use PowerShell.") from None


def main() -> int:
    """Ask for the values, then copy the finished block."""
    try:
        app_url = clean_app_url(input("App URL: "))
        client_id = input("Google client ID: ")
        client_secret = ask_hidden("Google client secret (stays hidden): ")
        copy_and_check(build_block(app_url, client_id, client_secret))
    except SecretsError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Nothing was copied.", file=sys.stderr)
        return 1
    print("Valid TOML, copied to clipboard")
    print(f"Redirect URI: {app_url}{CALLBACK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
