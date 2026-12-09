import base64
import csv
import hashlib
import io
import stat
import tarfile
import tomllib
import zipfile

import pytest

import build_wheels
from fakes import (
    LLAMA_LICENSE,
    add_file,
    add_symlink,
    fake_read_macho,
    spec_for,
    write_fake_archive,
)

PKG = "datasette_llama_server_mac"
INFO = f"{PKG}-{build_wheels.PACKAGE_VERSION}.dist-info"


def read_wheel(path):
    with zipfile.ZipFile(path) as zf:
        return {info.filename: (info, zf.read(info)) for info in zf.infolist()}


def test_wheel_filename(build):
    path = build()
    assert path.name == f"{PKG}-{build_wheels.PACKAGE_VERSION}-py3-none-macosx_14_0_arm64.whl"


def test_wheel_contents(build):
    entries = read_wheel(build())
    assert sorted(entries) == sorted(
        [
            f"{PKG}/__init__.py",
            f"{PKG}/_build.py",
            f"{PKG}/server.py",
            f"{PKG}/bin/LICENSE.llama.cpp",
            f"{PKG}/bin/llama-server",
            f"{PKG}/bin/libllama-server-impl.dylib",
            f"{PKG}/bin/libllama.1.dylib",
            f"{PKG}/bin/libggml.1.dylib",
            f"{INFO}/METADATA",
            f"{INFO}/WHEEL",
            f"{INFO}/RECORD",
            f"{INFO}/licenses/LICENSE",
            f"{INFO}/licenses/LICENSE.llama.cpp",
        ]
    )
    # dist-info comes last and RECORD is the final entry
    names = list(entries)
    assert names[-1] == f"{INFO}/RECORD"
    assert all(n.startswith(INFO) for n in names[names.index(f"{INFO}/METADATA") :])


def test_symlinked_dylibs_hold_real_bytes(build):
    entries = read_wheel(build())
    assert b"REAL libllama.1.1.1.dylib" in entries[f"{PKG}/bin/libllama.1.dylib"][1]
    assert b"REAL libggml.1.2.0.dylib" in entries[f"{PKG}/bin/libggml.1.dylib"][1]
    assert entries[f"{PKG}/bin/LICENSE.llama.cpp"][1] == LLAMA_LICENSE


def test_unrelated_files_left_out(build):
    names = set(read_wheel(build()))
    unwanted_names = [
        "llama-cli",
        "libunused.1.dylib",
        "libunused.1.0.0.dylib",
        "libllama-cli-impl.dylib",
        "libllama.1.1.1.dylib",
        "libllama.dylib",
    ]
    for unwanted in unwanted_names:
        assert f"{PKG}/bin/{unwanted}" not in names


def test_no_symlinks_and_exec_bit(build):
    entries = read_wheel(build())
    for name, (info, _) in entries.items():
        mode = info.external_attr >> 16
        assert stat.S_ISREG(mode), name
        assert info.create_system == 3
    server_mode = entries[f"{PKG}/bin/llama-server"][0].external_attr >> 16
    assert server_mode & 0o777 == 0o755
    init_mode = entries[f"{PKG}/__init__.py"][0].external_attr >> 16
    assert init_mode & 0o777 == 0o644


def test_wheel_file(build):
    wheel = read_wheel(build())[f"{INFO}/WHEEL"][1].decode()
    assert "Wheel-Version: 1.0\n" in wheel
    assert "Root-Is-Purelib: false\n" in wheel
    assert "Tag: py3-none-macosx_14_0_arm64\n" in wheel


def test_metadata(build):
    from email.parser import Parser

    text = read_wheel(build())[f"{INFO}/METADATA"][1].decode()
    message = Parser().parsestr(text)
    assert message["Metadata-Version"] == "2.4"
    assert message["Name"] == "datasette-llama-server-mac"
    assert message["Version"] == build_wheels.PACKAGE_VERSION
    assert message["Requires-Python"] == ">=3.11"
    assert message.get_all("Requires-Dist") == ["datasette-llama-server"]
    assert message["License-Expression"] == "Apache-2.0 AND MIT"
    assert message.get_all("License-File") == ["LICENSE", "LICENSE.llama.cpp"]
    assert message.get_all("Project-URL") == [
        "Homepage, https://github.com/datasette/datasette-llama-server-mac",
        "Changelog, https://github.com/datasette/datasette-llama-server-mac/releases",
        "Issues, https://github.com/datasette/datasette-llama-server-mac/issues",
        "datasette-llama-server, https://github.com/datasette/datasette-llama-server",
        "llama.cpp, https://github.com/ggml-org/llama.cpp",
    ]
    assert message["Description-Content-Type"] == "text/markdown"
    assert message.get_payload().startswith("# datasette-llama-server-mac\n")
    assert message["Summary"]


def test_pyproject_version_matches():
    # pyproject.toml is not used to build the wheel, so nothing else keeps
    # its version in step with the one build_wheels.py publishes
    pyproject = tomllib.loads((build_wheels.HERE / "pyproject.toml").read_text())
    assert pyproject["project"]["version"] == build_wheels.PACKAGE_VERSION


def test_build_py(build):
    source = read_wheel(build())[f"{PKG}/_build.py"][1].decode()
    namespace = {}
    exec(source, namespace)
    assert namespace["LLAMA_CPP_VERSION"] == build_wheels.LLAMA_CPP_VERSION
    assert namespace["LLAMA_CPP_BUILD"] == build_wheels.LLAMA_CPP_BUILD
    assert namespace["LLAMA_CPP_COMMIT"] == build_wheels.LLAMA_CPP_COMMIT
    assert namespace["ARCHITECTURE"] == "arm64"


def test_record(build):
    entries = read_wheel(build())
    record_name = f"{INFO}/RECORD"
    rows = list(csv.reader(io.StringIO(entries[record_name][1].decode())))
    listed = {row[0]: row for row in rows}
    assert set(listed) == set(entries)
    assert listed[record_name][1:] == ["", ""]
    for name, (_, data) in entries.items():
        if name == record_name:
            continue
        algorithm, _, encoded = listed[name][1].partition("=")
        assert algorithm == "sha256"
        digest = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        assert digest == hashlib.sha256(data).digest()
        assert int(listed[name][2]) == len(data)


def test_reproducible(build):
    first = build("one").read_bytes()
    second = build("two").read_bytes()
    assert first == second


def test_sha256_mismatch_refused(tmp_path, fake_archive):
    spec = spec_for(fake_archive)
    bad = build_wheels.dataclasses.replace(spec, sha256="0" * 64)
    with pytest.raises(build_wheels.BuildError, match="sha256 mismatch"):
        build_wheels.obtain_archive(bad, fake_archive.parent, tmp_path / "downloads")
    with pytest.raises(build_wheels.BuildError, match="sha256 mismatch"):
        build_wheels.build_wheel(bad, fake_archive, tmp_path / "dist", read=fake_read_macho)
    assert not (tmp_path / "dist").exists()


def test_obtain_archive_from_directory(tmp_path, fake_archive):
    spec = spec_for(fake_archive)
    assert build_wheels.obtain_archive(spec, fake_archive.parent, tmp_path / "d") == fake_archive
    with pytest.raises(build_wheels.BuildError, match="does not exist"):
        build_wheels.obtain_archive(spec, tmp_path, tmp_path / "d")


def test_missing_dependency_refused(tmp_path):
    archive = write_fake_archive(
        tmp_path / "a.tar.gz", server_deps=["@rpath/libmissing.1.dylib"]
    )
    with pytest.raises(build_wheels.BuildError, match="libmissing.1.dylib"):
        build_wheels.build_wheel(spec_for(archive), archive, tmp_path / "dist", read=fake_read_macho)


def test_non_system_absolute_dependency_refused(tmp_path):
    archive = write_fake_archive(
        tmp_path / "a.tar.gz", server_deps=["/opt/homebrew/lib/libfoo.dylib"]
    )
    with pytest.raises(build_wheels.BuildError, match="would not be bundled"):
        build_wheels.build_wheel(spec_for(archive), archive, tmp_path / "dist", read=fake_read_macho)


def test_missing_loader_path_rpath_refused(tmp_path):
    archive = write_fake_archive(tmp_path / "a.tar.gz", server_rpaths=["/usr/local/lib"])
    with pytest.raises(build_wheels.BuildError, match="rpaths"):
        build_wheels.build_wheel(spec_for(archive), archive, tmp_path / "dist", read=fake_read_macho)


def test_newer_minos_refused(tmp_path, fake_archive):
    def read(path):
        info = fake_read_macho(path)
        info.minos = (15, 0)
        return info

    with pytest.raises(build_wheels.BuildError, match="needs macOS 15.0"):
        build_wheels.build_wheel(spec_for(fake_archive), fake_archive, tmp_path / "dist", read=read)


def test_wrong_architecture_refused(tmp_path, fake_archive):
    def read(path):
        info = fake_read_macho(path)
        info.cputype = 0x01000007
        return info

    with pytest.raises(build_wheels.BuildError, match="CPU type"):
        build_wheels.build_wheel(spec_for(fake_archive), fake_archive, tmp_path / "dist", read=read)


def unsafe_archive(path, add_member):
    with tarfile.open(path, "w:gz") as tar:
        add_file(tar, "top/llama-server", b"x")
        add_member(tar)
    return path


@pytest.mark.parametrize(
    "add_member",
    [
        lambda tar: add_file(tar, "../evil", b"x"),
        lambda tar: add_file(tar, "top/../../evil", b"x"),
        lambda tar: add_file(tar, "/etc/evil", b"x"),
        lambda tar: add_symlink(tar, "top/libx.dylib", "/usr/lib/libSystem.B.dylib"),
        lambda tar: add_symlink(tar, "top/libx.dylib", "../../outside"),
        lambda tar: add_symlink(tar, "top/sub/libx.dylib", "../../../outside"),
    ],
    ids=[
        "dotdot",
        "nested-dotdot",
        "absolute",
        "absolute-symlink",
        "escaping-symlink",
        "nested-escaping-symlink",
    ],
)
def test_unsafe_archive_refused(tmp_path, add_member):
    archive = unsafe_archive(tmp_path / "bad.tar.gz", add_member)
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(build_wheels.UnsafeArchiveError):
        build_wheels.safe_extract(archive, dest)
    assert list(dest.iterdir()) == []


def test_device_member_refused(tmp_path):
    def add_fifo(tar):
        info = tarfile.TarInfo("top/fifo")
        info.type = tarfile.FIFOTYPE
        tar.addfile(info)

    archive = unsafe_archive(tmp_path / "bad.tar.gz", add_fifo)
    with pytest.raises(build_wheels.UnsafeArchiveError):
        build_wheels.safe_extract(archive, tmp_path)


def test_internal_symlink_allowed(tmp_path):
    archive = unsafe_archive(
        tmp_path / "ok.tar.gz", lambda tar: add_symlink(tar, "top/link", "llama-server")
    )
    dest = tmp_path / "out"
    dest.mkdir()
    build_wheels.safe_extract(archive, dest)
    assert (dest / "top" / "link").resolve() == (dest / "top" / "llama-server").resolve()


def test_main_builds_from_archives_dir(tmp_path, fake_archive, monkeypatch, capsys):
    monkeypatch.setattr(build_wheels, "ARCHIVE", spec_for(fake_archive))
    monkeypatch.setattr(build_wheels, "read_macho", fake_read_macho)
    out = tmp_path / "dist"
    code = build_wheels.main(
        ["--archives", str(fake_archive.parent), "--out", str(out)]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert str(out / build_wheels.wheel_filename()) in output
    assert "-rwxr-xr-x" in output
    assert f"{PKG}/bin/llama-server" in output


def test_main_reports_errors(tmp_path, capsys):
    code = build_wheels.main(["--archives", str(tmp_path), "--out", str(tmp_path / "dist")])
    assert code == 1
    assert "does not exist" in capsys.readouterr().err
