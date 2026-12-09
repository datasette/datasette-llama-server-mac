# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build the datasette-llama-server-mac wheel from a llama.cpp release archive.

Usage:

    uv run build_wheels.py [--archives DIR] [--out dist]

The wheel holds llama.cpp's prebuilt llama-server for Apple Silicon Macs, plus
the dylibs it loads. It is written directly as a zip file.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import io
import pathlib
import posixpath
import shutil
import stat
import struct
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from typing import Callable

# To move to a new llama.cpp release:
# 1. Find the build tag that upstream's stable release points at (the
#    nightly-tag.txt asset of the release, e.g. b12977).
# 2. Download llama-<tag>-bin-macos-arm64.tar.gz from
#    https://github.com/ggml-org/llama.cpp/releases/tag/<tag>, check it
#    against the digest GitHub shows for the asset, and record it in ARCHIVE.
# 3. Set LLAMA_CPP_VERSION and LLAMA_CPP_COMMIT from `llama-server --version`.
# 4. Set PACKAGE_VERSION. It is LLAMA_CPP_VERSION plus an alpha suffix while
#    this package is in alpha: a0 for the first release of a llama.cpp build,
#    a1 and so on to republish the same build with packaging fixes.
LLAMA_CPP_VERSION = "1.1.1"
LLAMA_CPP_BUILD = "b12977"
LLAMA_CPP_COMMIT = "1579b0254"
PACKAGE_VERSION = LLAMA_CPP_VERSION + "a0"

RELEASE_URL = "https://github.com/ggml-org/llama.cpp/releases/download/{build}/{filename}"

# pip only accepts macosx_<major>_0 tags from macOS 11 on. The binaries need
# 13.3, so the lowest tag that is never installed where they cannot run is 14.0.
MACOS_TAG_VERSION = (14, 0)

# Only Apple Silicon is supported. Adding another platform would mean pinning
# its archive too, building one wheel per archive with its own platform tag and
# CPU type, and checking its binaries the way the arm64 ones are checked.
ARCH = "arm64"
CPU_TYPE_ARM64 = 0x0100000C
PLATFORM_TAG = f"macosx_{MACOS_TAG_VERSION[0]}_{MACOS_TAG_VERSION[1]}_{ARCH}"

PACKAGE_NAME = "datasette-llama-server-mac"
MODULE_NAME = "datasette_llama_server_mac"
ENTRY_BINARY = "llama-server"
LLAMA_LICENSE_NAME = "LICENSE.llama.cpp"
REPO_URL = "https://github.com/datasette/datasette-llama-server-mac"
PLUGIN_URL = "https://github.com/datasette/datasette-llama-server"

# Fixed timestamp for every zip entry so rebuilds are byte-identical.
ZIP_DATE_TIME = (2020, 1, 1, 0, 0, 0)

HERE = pathlib.Path(__file__).resolve().parent


@dataclasses.dataclass(frozen=True)
class ArchiveSpec:
    filename: str
    sha256: str
    build: str = LLAMA_CPP_BUILD

    @property
    def url(self) -> str:
        return RELEASE_URL.format(build=self.build, filename=self.filename)


ARCHIVE = ArchiveSpec(
    filename=f"llama-{LLAMA_CPP_BUILD}-bin-macos-{ARCH}.tar.gz",
    sha256="3eca6041c3a4e1a42c56136c34b88c55f5dc52028b8947f3e688548de1d7b1c9",
)


class BuildError(Exception):
    pass


class UnsafeArchiveError(BuildError):
    pass


# Archives


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: pathlib.Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise BuildError(
            f"sha256 mismatch for {path}:\n  expected {expected}\n  got      {actual}"
        )


def obtain_archive(
    spec: ArchiveSpec,
    archives_dir: pathlib.Path | None,
    download_dir: pathlib.Path,
) -> pathlib.Path:
    """Return a verified local copy of the archive, downloading it if needed."""
    if archives_dir is not None:
        path = archives_dir / spec.filename
        if not path.is_file():
            raise BuildError(f"{path} does not exist")
    else:
        path = download_dir / spec.filename
        if not path.is_file() or sha256_file(path) != spec.sha256:
            download_dir.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".part")
            print(f"Downloading {spec.url}", file=sys.stderr)
            with urllib.request.urlopen(spec.url) as response, open(partial, "wb") as fp:
                shutil.copyfileobj(response, fp)
            partial.replace(path)
    verify_sha256(path, spec.sha256)
    return path


def check_tar_members(members: list[tarfile.TarInfo]) -> None:
    for member in members:
        name = member.name
        parts = pathlib.PurePosixPath(name).parts
        if name.startswith("/") or ".." in parts:
            raise UnsafeArchiveError(f"unsafe path in archive: {name!r}")
        if member.issym() or member.islnk():
            target = member.linkname
            if target.startswith("/"):
                raise UnsafeArchiveError(f"absolute link in archive: {name!r} -> {target!r}")
            if member.issym():
                target = posixpath.join(posixpath.dirname(name), target)
            normalized = posixpath.normpath(target)
            if normalized == ".." or normalized.startswith("../"):
                raise UnsafeArchiveError(
                    f"link points outside the archive: {name!r} -> {member.linkname!r}"
                )
        elif not (member.isfile() or member.isdir()):
            raise UnsafeArchiveError(f"unsupported member type in archive: {name!r}")


def safe_extract(archive: pathlib.Path, dest: pathlib.Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        check_tar_members(tar.getmembers())
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)


def find_release_dir(extracted: pathlib.Path) -> pathlib.Path:
    entries = [p for p in extracted.iterdir() if not p.name.startswith(".")]
    if len(entries) != 1 or not entries[0].is_dir() or entries[0].is_symlink():
        raise BuildError(
            f"expected one top-level directory in the archive, found {sorted(p.name for p in entries)}"
        )
    release_dir = entries[0]
    if not (release_dir / ENTRY_BINARY).is_file():
        raise BuildError(f"{ENTRY_BINARY} not found in {release_dir.name}/")
    return release_dir


# Mach-O


@dataclasses.dataclass
class MachO:
    cputype: int
    minos: tuple[int, int] | None
    rpaths: list[str]
    dependencies: list[str]


LC_REQ_DYLD = 0x80000000
LC_LOAD_DYLIB = 0xC
LC_LOAD_WEAK_DYLIB = 0x18 | LC_REQ_DYLD
LC_REEXPORT_DYLIB = 0x1F | LC_REQ_DYLD
LC_LAZY_LOAD_DYLIB = 0x20
LC_LOAD_UPWARD_DYLIB = 0x23 | LC_REQ_DYLD
LC_RPATH = 0x1C | LC_REQ_DYLD
LC_VERSION_MIN_MACOSX = 0x24
LC_BUILD_VERSION = 0x32
LOAD_COMMANDS = {
    LC_LOAD_DYLIB,
    LC_LOAD_WEAK_DYLIB,
    LC_REEXPORT_DYLIB,
    LC_LAZY_LOAD_DYLIB,
    LC_LOAD_UPWARD_DYLIB,
}
MH_MAGIC_64 = 0xFEEDFACF
PLATFORM_MACOS = 1


def _cstring(data: bytes, offset: int, end: int) -> str:
    raw = data[offset:end]
    return raw.split(b"\0", 1)[0].decode("utf-8")


def read_macho(path: pathlib.Path) -> MachO:
    """Parse the load commands of a thin 64-bit little-endian Mach-O file."""
    data = path.read_bytes()
    if len(data) < 32:
        raise BuildError(f"{path.name} is too small to be a Mach-O file")
    (magic,) = struct.unpack_from("<I", data, 0)
    if magic != MH_MAGIC_64:
        raise BuildError(f"{path.name} is not a thin 64-bit Mach-O file (magic {magic:#x})")
    cputype, _subtype, _filetype, ncmds, _sizeofcmds = struct.unpack_from("<iIIII", data, 4)
    result = MachO(cputype=cputype & 0xFFFFFFFF, minos=None, rpaths=[], dependencies=[])
    offset = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, offset)
        end = offset + cmdsize
        if cmd in LOAD_COMMANDS:
            (name_offset,) = struct.unpack_from("<I", data, offset + 8)
            result.dependencies.append(_cstring(data, offset + name_offset, end))
        elif cmd == LC_RPATH:
            (path_offset,) = struct.unpack_from("<I", data, offset + 8)
            result.rpaths.append(_cstring(data, offset + path_offset, end))
        elif cmd == LC_BUILD_VERSION:
            platform, minos = struct.unpack_from("<II", data, offset + 8)
            if platform == PLATFORM_MACOS:
                result.minos = (minos >> 16, (minos >> 8) & 0xFF)
        elif cmd == LC_VERSION_MIN_MACOSX:
            (version,) = struct.unpack_from("<I", data, offset + 8)
            result.minos = (version >> 16, (version >> 8) & 0xFF)
        offset = end
    return result


SYSTEM_PREFIXES = ("/usr/lib/", "/System/Library/")
LOCAL_PREFIXES = ("@rpath/", "@loader_path/", "@executable_path/")
RPATHS_FOR_SAME_DIRECTORY = {"@loader_path", "@executable_path"}


def resolve_member(release_dir: pathlib.Path, name: str) -> pathlib.Path:
    """Follow symlinks for name inside release_dir, refusing to leave it."""
    if "/" in name or name in ("", ".", ".."):
        raise BuildError(f"unexpected library name {name!r}")
    candidate = release_dir / name
    if not candidate.exists():
        raise BuildError(f"{name} is needed but is not in the archive")
    real = candidate.resolve()
    if not real.is_relative_to(release_dir.resolve()):
        raise UnsafeArchiveError(f"{name} resolves outside the archive: {real}")
    if not real.is_file():
        raise BuildError(f"{name} is not a regular file")
    return real


def dependency_closure(
    release_dir: pathlib.Path,
    read: Callable[[pathlib.Path], MachO] = read_macho,
) -> dict[str, pathlib.Path]:
    """Map every file llama-server loads (by the name it asks for) to its real file.

    The result includes llama-server itself.
    """
    entry_path = resolve_member(release_dir, ENTRY_BINARY)
    entry = read(entry_path)
    normalized_rpaths = {r.rstrip("/").removesuffix("/.") for r in entry.rpaths}
    if not normalized_rpaths & RPATHS_FOR_SAME_DIRECTORY:
        raise BuildError(
            f"{ENTRY_BINARY} has rpaths {entry.rpaths}, expected @loader_path, "
            "so the bundled libraries would not be found next to it"
        )
    closure = {ENTRY_BINARY: entry_path}
    queue = [(ENTRY_BINARY, entry)]
    while queue:
        name, info = queue.pop()
        if info.cputype != CPU_TYPE_ARM64:
            raise BuildError(f"{name} has CPU type {info.cputype:#x}, expected arm64")
        if info.minos is None:
            raise BuildError(f"{name} does not declare a minimum macOS version")
        if info.minos > MACOS_TAG_VERSION:
            raise BuildError(
                f"{name} needs macOS {info.minos[0]}.{info.minos[1]} but the wheel tag "
                f"{PLATFORM_TAG} claims {MACOS_TAG_VERSION[0]}.{MACOS_TAG_VERSION[1]}. "
                "Raise MACOS_TAG_VERSION."
            )
        for dependency in info.dependencies:
            if dependency.startswith(SYSTEM_PREFIXES):
                continue
            prefix = next((p for p in LOCAL_PREFIXES if dependency.startswith(p)), None)
            if prefix is None:
                raise BuildError(f"{name} depends on {dependency}, which would not be bundled")
            requested = dependency[len(prefix) :]
            if requested in closure:
                continue
            real = resolve_member(release_dir, requested)
            closure[requested] = real
            queue.append((requested, read(real)))
    return closure


# Wheel


def wheel_filename() -> str:
    return f"{MODULE_NAME}-{PACKAGE_VERSION}-py3-none-{PLATFORM_TAG}.whl"


def dist_info_dir() -> str:
    return f"{MODULE_NAME}-{PACKAGE_VERSION}.dist-info"


def build_py(spec: ArchiveSpec) -> str:
    return (
        "# Generated by build_wheels.py. Do not edit.\n"
        f"LLAMA_CPP_VERSION = {LLAMA_CPP_VERSION!r}\n"
        f"LLAMA_CPP_BUILD = {spec.build!r}\n"
        f"LLAMA_CPP_COMMIT = {LLAMA_CPP_COMMIT!r}\n"
        f"ARCHITECTURE = {ARCH!r}\n"
        f"SOURCE_URL = {spec.url!r}\n"
        f"SOURCE_SHA256 = {spec.sha256!r}\n"
    )


def metadata(readme: str) -> str:
    headers = [
        ("Metadata-Version", "2.4"),
        ("Name", PACKAGE_NAME),
        ("Version", PACKAGE_VERSION),
        (
            "Summary",
            f"llama.cpp's llama-server {LLAMA_CPP_VERSION} ({LLAMA_CPP_BUILD}) for Apple Silicon Macs, "
            "for use with datasette-llama-server",
        ),
        ("Author", "Datasette"),
        ("License-Expression", "Apache-2.0 AND MIT"),
        ("License-File", "LICENSE"),
        ("License-File", LLAMA_LICENSE_NAME),
        ("Project-URL", f"Homepage, {REPO_URL}"),
        ("Project-URL", f"Changelog, {REPO_URL}/releases"),
        ("Project-URL", f"Issues, {REPO_URL}/issues"),
        ("Project-URL", f"datasette-llama-server, {PLUGIN_URL}"),
        ("Project-URL", "llama.cpp, https://github.com/ggml-org/llama.cpp"),
        ("Classifier", "Framework :: Datasette"),
        ("Classifier", "Operating System :: MacOS"),
        ("Requires-Python", ">=3.11"),
        ("Requires-Dist", "datasette-llama-server"),
        ("Description-Content-Type", "text/markdown"),
    ]
    head = "".join(f"{key}: {value}\n" for key, value in headers)
    return head + "\n" + readme


def wheel_file() -> str:
    return (
        "Wheel-Version: 1.0\n"
        "Generator: datasette-llama-server-mac build_wheels.py\n"
        "Root-Is-Purelib: false\n"
        f"Tag: py3-none-{PLATFORM_TAG}\n"
    )


def record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def write_wheel(path: pathlib.Path, files: dict[str, tuple[bytes, int]], record_name: str) -> None:
    """Write files (name -> (data, mode)) and a RECORD as a reproducible zip."""
    dist_info_prefix = record_name.rsplit("/", 1)[0] + "/"
    package_names = sorted(n for n in files if not n.startswith(dist_info_prefix))
    dist_info_names = sorted(n for n in files if n.startswith(dist_info_prefix))
    order = package_names + dist_info_names

    record = io.StringIO()
    for name in order:
        data = files[name][0]
        record.write(f"{name},{record_hash(data)},{len(data)}\n")
    record.write(f"{record_name},,\n")
    entries = [(name, *files[name]) for name in order]
    entries.append((record_name, record.getvalue().encode("utf-8"), 0o644))

    partial = path.with_name(path.name + ".part")
    with zipfile.ZipFile(partial, "w") as zf:
        for name, data, mode in entries:
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE_TIME)
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | mode) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data, compresslevel=9)
    partial.replace(path)


def build_wheel(
    spec: ArchiveSpec,
    archive: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    read: Callable[[pathlib.Path], MachO] | None = None,
    source_dir: pathlib.Path = HERE,
) -> pathlib.Path:
    """Build the wheel from a release archive and return its path."""
    if read is None:
        read = read_macho
    verify_sha256(archive, spec.sha256)
    readme = (source_dir / "README.md").read_text(encoding="utf-8")
    modules = sorted((source_dir / MODULE_NAME).glob("*.py"))
    apache_license = (source_dir / "LICENSE").read_bytes()

    with tempfile.TemporaryDirectory() as tmp:
        extracted = pathlib.Path(tmp)
        safe_extract(archive, extracted)
        release_dir = find_release_dir(extracted)
        closure = dependency_closure(release_dir, read)
        llama_license = (release_dir / "LICENSE").read_bytes()

        files: dict[str, tuple[bytes, int]] = {
            f"{MODULE_NAME}/{module.name}": (module.read_bytes(), 0o644) for module in modules
        }
        files[f"{MODULE_NAME}/_build.py"] = (build_py(spec).encode("utf-8"), 0o644)
        files[f"{MODULE_NAME}/bin/{LLAMA_LICENSE_NAME}"] = (llama_license, 0o644)
        for name, real in closure.items():
            files[f"{MODULE_NAME}/bin/{name}"] = (real.read_bytes(), 0o755)

    info = dist_info_dir()
    files[f"{info}/METADATA"] = (metadata(readme).encode("utf-8"), 0o644)
    files[f"{info}/WHEEL"] = (wheel_file().encode("utf-8"), 0o644)
    files[f"{info}/licenses/LICENSE"] = (apache_license, 0o644)
    files[f"{info}/licenses/{LLAMA_LICENSE_NAME}"] = (llama_license, 0o644)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / wheel_filename()
    write_wheel(path, files, f"{info}/RECORD")
    return path


def describe_wheel(path: pathlib.Path) -> str:
    lines = [f"{path}", f"  size:   {path.stat().st_size:,} bytes", f"  sha256: {sha256_file(path)}"]
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            mode = stat.filemode(info.external_attr >> 16)
            lines.append(f"  {mode} {info.file_size:>12,}  {info.filename}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--archives",
        type=pathlib.Path,
        help="directory holding the release archive; if omitted it is downloaded",
    )
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "dist")
    parser.add_argument(
        "--download-dir",
        type=pathlib.Path,
        default=HERE / "build" / "archives",
        help="where downloaded archives are kept",
    )
    args = parser.parse_args(argv)

    try:
        archive = obtain_archive(ARCHIVE, args.archives, args.download_dir)
        path = build_wheel(ARCHIVE, archive, args.out)
        print(describe_wheel(path))
    except BuildError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
