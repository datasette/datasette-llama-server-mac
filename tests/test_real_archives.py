"""Build from the real llama.cpp archives and check the result with macOS tools.

Run with: uv run pytest --archives=DIR
"""

import pathlib
import subprocess
import sys
import zipfile

import pytest

import build_wheels

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS tools")


@pytest.fixture
def archives_dir(request):
    value = request.config.getoption("--archives")
    if not value or not pathlib.Path(value).is_dir():
        pytest.skip("pass --archives=DIR to test the real release archive")
    return pathlib.Path(value)


def otool_rpath_dependencies(path):
    """@rpath/ names that otool -L reports for path, excluding its own install id."""
    own_id = subprocess.run(
        ["otool", "-D", str(path)], capture_output=True, text=True, check=True
    ).stdout.splitlines()[1:]
    lines = subprocess.run(
        ["otool", "-L", str(path)], capture_output=True, text=True, check=True
    ).stdout.splitlines()[1:]
    names = [line.strip().split(" (compatibility")[0] for line in lines]
    if own_id and names and names[0] == own_id[0].strip():
        names = names[1:]
    return {n.removeprefix("@rpath/") for n in names if n.startswith("@rpath/")}


def otool_closure(directory):
    found = {"llama-server"}
    queue = ["llama-server"]
    while queue:
        name = queue.pop()
        for dependency in otool_rpath_dependencies(directory / name):
            if dependency not in found:
                found.add(dependency)
                queue.append(dependency)
    return found


def test_real_archive(archives_dir, tmp_path):
    spec = build_wheels.ARCHIVE
    archive = archives_dir / spec.filename
    if not archive.exists():
        pytest.skip(f"{spec.filename} not in {archives_dir}")
    wheel = build_wheels.build_wheel(spec, archive, tmp_path / "dist")

    extracted = tmp_path / "wheel"
    with zipfile.ZipFile(wheel) as zf:
        for info in zf.infolist():
            assert (info.external_attr >> 16) & 0o170000 == 0o100000, info.filename
            zf.extract(info, extracted)
            (extracted / info.filename).chmod((info.external_attr >> 16) & 0o777)
    bin_dir = extracted / "datasette_llama_server_mac" / "bin"
    bundled = {p.name for p in bin_dir.iterdir()} - {build_wheels.LLAMA_LICENSE_NAME}

    # The bundled set is exactly the closure otool reports, starting from llama-server
    assert bundled == otool_closure(bin_dir)
    original = tmp_path / "original"
    original.mkdir()
    build_wheels.safe_extract(archive, original)
    release_dir = build_wheels.find_release_dir(original)
    for name in bundled:
        assert otool_rpath_dependencies(bin_dir / name) <= bundled
        assert (bin_dir / name).read_bytes() == (release_dir / name).resolve().read_bytes()
        assert build_wheels.read_macho(bin_dir / name).minos <= build_wheels.MACOS_TAG_VERSION
        subprocess.run(["codesign", "-v", str(bin_dir / name)], check=True)
    assert (bin_dir / "llama-server").stat().st_mode & 0o111
    assert "libggml-metal.1.dylib" in bundled
