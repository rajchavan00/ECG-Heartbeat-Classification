"""One-command benchmark. Stops on any stage failure."""

import os
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4")
    for stage in (
        "prepare",
        "train",
        "network",
        "select_models",
        "evaluate",
        "dashboard",
        "test_project",
    ):
        args = sys.argv[1:] if stage == "prepare" else []
        subprocess.run(
            [sys.executable, f"{stage}.py", *args], check=True, cwd=root, env=env
        )


if __name__ == "__main__":
    main()
