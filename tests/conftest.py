import pytest

import build_wheels
from fakes import fake_read_macho, spec_for, write_fake_archive


def pytest_addoption(parser):
    # Use the --archives=DIR form: with a space pytest takes DIR as a test path.
    parser.addoption(
        "--archives",
        default=None,
        help="directory with the real llama.cpp macOS release archive (macOS only tests)",
    )


@pytest.fixture
def fake_archive(tmp_path):
    archives = tmp_path / "archives"
    archives.mkdir()
    return write_fake_archive(archives / "llama-b99999-bin-macos-arm64.tar.gz")


@pytest.fixture
def build(tmp_path, fake_archive):
    def build(out_name="dist", archive=fake_archive):
        return build_wheels.build_wheel(
            spec_for(archive), archive, tmp_path / out_name, read=fake_read_macho
        )

    return build
