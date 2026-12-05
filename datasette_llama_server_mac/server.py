"""Run the bundled llama-server, passing every argument through:

python -m datasette_llama_server_mac.server --port 8080 -hf user/repo
"""

import os
import sys

from . import get_llama_server_path


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    path = get_llama_server_path()
    if path is None:
        sys.exit("datasette-llama-server-mac: the bundled llama-server binary is missing")
    # Replace this process, so signals and the exit code are llama-server's own
    os.execv(path, [path, *args])


if __name__ == "__main__":
    main()
