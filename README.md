# datasette-llama-server-mac

llama.cpp's `llama-server` for macOS, packaged as a Python wheel for [datasette-llama-server](https://github.com/datasette/datasette-llama-server). It is a separate package from the plugin, maintained alongside it.

Install it in the same environment as Datasette:
```bash
datasette install datasette-llama-server-mac
```
or
```bash
pip install datasette-llama-server-mac
```
This also installs `datasette-llama-server`. The plugin finds the bundled binary automatically, so there is no need to install llama.cpp with Homebrew or set the plugin's `path` option. A `path` in the plugin configuration still takes precedence over this package.

## What is inside

The wheel contains the `llama-server` executable from an official [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases), together with the llama.cpp and ggml libraries it loads. The other llama.cpp tools in the release are left out.

This version bundles llama.cpp 1.1.1, build [`b12977`](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) (commit `1579b0254`), the build that llama.cpp's stable `v1.1.1` release points at. The files are the unmodified contents of `llama-b12977-bin-macos-arm64.tar.gz` from that release. The package version matches the llama.cpp version.

Python code can find the binary with:
```python
from datasette_llama_server_mac import get_llama_server_path

print(get_llama_server_path())
```
`datasette_llama_server_mac._build` records the llama.cpp version, build tag, commit and the archive it came from.

## Supported platforms

macOS 14 or later on Apple Silicon (`arm64`). llama-server uses Metal for GPU acceleration.

The llama.cpp binaries need macOS 13.3. pip can only target whole major macOS versions, so the wheel is tagged for macOS 14.

Intel Macs are not supported by this package, and neither are Linux or Windows. On those, install llama-server another way, for example `brew install llama.cpp` on an Intel Mac, and point the plugin at it with its `path` setting if it is not on your `PATH`. See the datasette-llama-server README for details.

## Building the wheel

The wheel is built by `build_wheels.py`, not by `uv build` or `pip wheel`, which are deliberately disabled for this project. From the project directory:
```bash
uv run build_wheels.py
```
This downloads the pinned release archive from GitHub, checks its SHA-256 digest, and writes the wheel to `dist/`. To use an archive you have already downloaded, pass the directory that holds it:
```bash
uv run build_wheels.py --archives path/to/archives
```
Builds are reproducible: the same archive always produces a byte-identical wheel.

The archive keeps its libraries behind symlinks (`libllama.1.dylib -> libllama.1.1.1.dylib`), which wheels cannot hold. The script reads the load commands of `llama-server` and each library it needs, and stores each library's real bytes under the name the loader asks for. Binaries are copied unchanged, so their code signatures stay valid.

To move to a newer llama.cpp release, update the constants at the top of `build_wheels.py`, as described in the comment there.

Run the tests with:
```bash
uv run pytest
```
On macOS, add `--archives=path/to/archives` (with the `=`) to also build from the real archive and compare the bundled libraries with what `otool -L` reports.

## Licenses

This package is licensed under the Apache License 2.0, like datasette-llama-server. See `LICENSE`.

The bundled llama.cpp binaries are licensed under the MIT License, copyright the ggml authors. The license is included in the wheel as `datasette_llama_server_mac/bin/LICENSE.llama.cpp`.
