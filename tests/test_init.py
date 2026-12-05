import importlib.util
import os
import pathlib
import shutil

import datasette_llama_server_mac

SOURCE = pathlib.Path(datasette_llama_server_mac.__file__)


def load_copy(tmp_path):
    package = tmp_path / "datasette_llama_server_mac"
    package.mkdir()
    shutil.copy(SOURCE, package / "__init__.py")
    spec = importlib.util.spec_from_file_location(
        "copied_datasette_llama_server_mac", package / "__init__.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return package, module


def test_none_without_binary(tmp_path):
    _, module = load_copy(tmp_path)
    assert module.get_llama_server_path() is None


def test_none_when_not_executable(tmp_path):
    package, module = load_copy(tmp_path)
    (package / "bin").mkdir()
    (package / "bin" / "llama-server").write_text("")
    os.chmod(package / "bin" / "llama-server", 0o644)
    assert module.get_llama_server_path() is None


def test_path_when_bundled(tmp_path):
    package, module = load_copy(tmp_path)
    (package / "bin").mkdir()
    binary = package / "bin" / "llama-server"
    binary.write_text("")
    os.chmod(binary, 0o755)
    assert module.get_llama_server_path() == str(binary)


def test_source_tree_has_no_binary():
    assert datasette_llama_server_mac.get_llama_server_path() is None
