import os
import pathlib
import shutil
import subprocess
import sys

import pytest

import datasette_llama_server_mac
from datasette_llama_server_mac import server

SOURCE_DIR = pathlib.Path(datasette_llama_server_mac.__file__).parent


def test_missing_binary_exits_with_message(monkeypatch):
    monkeypatch.setattr(server, "get_llama_server_path", lambda: None)
    with pytest.raises(SystemExit) as excinfo:
        server.main(["--version"])
    assert "llama-server binary is missing" in str(excinfo.value)


def test_main_execs_binary_with_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(server, "get_llama_server_path", lambda: "/opt/bin/llama-server")
    monkeypatch.setattr(os, "execv", lambda path, argv: calls.append((path, argv)))
    server.main(["--args", "--here"])
    assert calls == [("/opt/bin/llama-server", ["/opt/bin/llama-server", "--args", "--here"])]


def test_main_defaults_to_command_line_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["server.py", "--port", "8080"])
    monkeypatch.setattr(server, "get_llama_server_path", lambda: "/opt/bin/llama-server")
    monkeypatch.setattr(os, "execv", lambda path, argv: calls.append(argv))
    server.main()
    assert calls == [["/opt/bin/llama-server", "--port", "8080"]]


def test_python_dash_m_passes_arguments_and_exit_code(tmp_path):
    package = tmp_path / "datasette_llama_server_mac"
    package.mkdir()
    for name in ("__init__.py", "server.py"):
        shutil.copy(SOURCE_DIR / name, package / name)
    (package / "bin").mkdir()
    binary = package / "bin" / "llama-server"
    binary.write_text('#!/bin/sh\necho "$0"\nfor arg in "$@"; do echo "$arg"; done\nexit 7\n')
    binary.chmod(0o755)
    result = subprocess.run(
        [sys.executable, "-m", "datasette_llama_server_mac.server", "--args", "--here", "a b"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )
    assert result.stdout.splitlines() == [str(binary), "--args", "--here", "a b"]
    assert result.returncode == 7
