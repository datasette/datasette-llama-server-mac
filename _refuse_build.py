"""Build backend that refuses to build.

The wheels for this package must contain the llama-server binary, which only
build_wheels.py knows how to add. This backend exists so that `uv build` or
`pip wheel .` fail instead of producing a wheel without the binary.
"""

MESSAGE = (
    "datasette-llama-server-mac cannot be built with a standard build tool. "
    "Run `uv run build_wheels.py` instead."
)


def _refuse(*args, **kwargs):
    raise SystemExit(MESSAGE)


build_wheel = _refuse
build_sdist = _refuse
build_editable = _refuse
