"""Fake release archives and a fake Mach-O reader for the tests."""

import dataclasses
import hashlib
import io
import pathlib
import tarfile

import build_wheels


def fake_binary(deps=(), rpaths=("@loader_path",), minos="13.3", cputype=0x0100000C):
    """Content understood by fake_read_macho in place of a real Mach-O file."""
    lines = [
        "FAKE-MACHO",
        f"CPU {cputype:#x}",
        f"MINOS {minos}",
        "RPATHS " + " ".join(rpaths),
        "DEPS " + " ".join(deps),
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def fake_read_macho(path):
    fields = {}
    for line in path.read_text().splitlines()[1:]:
        key, _, value = line.partition(" ")
        fields[key] = value.split()
    major, minor = fields["MINOS"][0].split(".")
    return build_wheels.MachO(
        cputype=int(fields["CPU"][0], 16),
        minos=(int(major), int(minor)),
        rpaths=fields["RPATHS"],
        dependencies=fields["DEPS"],
    )


def add_file(tar, name, data, mode=0o755):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = mode
    tar.addfile(info, io.BytesIO(data))


def add_symlink(tar, name, target):
    info = tarfile.TarInfo(name)
    info.type = tarfile.SYMTYPE
    info.linkname = target
    tar.addfile(info)


def add_versioned_dylib(tar, top, stem, version, deps=()):
    real = f"lib{stem}.{version}.dylib"
    add_file(tar, f"{top}/{real}", fake_binary(deps) + f"REAL {real}\n".encode())
    add_symlink(tar, f"{top}/lib{stem}.1.dylib", real)
    add_symlink(tar, f"{top}/lib{stem}.dylib", f"lib{stem}.1.dylib")


LLAMA_LICENSE = b"MIT License\n\nCopyright (c) The ggml authors\n"


def write_fake_archive(path, server_deps=None, server_rpaths=("@loader_path",)):
    top = "llama-b99999"
    if server_deps is None:
        server_deps = [
            "/usr/lib/librdma.dylib",
            "@rpath/libllama-server-impl.dylib",
            "@rpath/libllama.1.dylib",
            "/System/Library/Frameworks/Metal.framework/Versions/A/Metal",
            "/usr/lib/libSystem.B.dylib",
        ]
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(top)
        info.type = tarfile.DIRTYPE
        info.mode = 0o755
        tar.addfile(info)
        add_file(tar, f"{top}/llama-server", fake_binary(server_deps, server_rpaths))
        add_file(
            tar,
            f"{top}/libllama-server-impl.dylib",
            fake_binary(["@rpath/libllama.1.dylib", "@rpath/libggml.1.dylib"]),
        )
        add_versioned_dylib(tar, top, "llama", "1.1.1", ["@rpath/libggml.1.dylib"])
        add_versioned_dylib(tar, top, "ggml", "1.2.0", ["/usr/lib/libc++.1.dylib"])
        add_versioned_dylib(tar, top, "unused", "1.0.0")
        add_file(tar, f"{top}/llama-cli", fake_binary(["@rpath/libunused.1.dylib"]))
        add_file(tar, f"{top}/libllama-cli-impl.dylib", fake_binary())
        add_file(tar, f"{top}/LICENSE", LLAMA_LICENSE, mode=0o644)
    return path


def spec_for(archive):
    digest = hashlib.sha256(pathlib.Path(archive).read_bytes()).hexdigest()
    return dataclasses.replace(build_wheels.ARCHIVE, filename=archive.name, sha256=digest)
