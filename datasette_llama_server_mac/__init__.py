import os
import pathlib


def get_llama_server_path() -> str | None:
    """Return the path to the bundled llama-server, or None if it is missing."""
    path = pathlib.Path(__file__).parent / "bin" / "llama-server"
    if path.is_file() and os.access(path, os.X_OK):
        return str(path)
    return None
