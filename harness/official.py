"""The organisers' metric and streaming code, imported from a pinned commit of their repo."""

import os
import subprocess
import sys

COMMIT = "7160f93"
BIN_EDGES = (0.0, 40.0, 90.0, 300.0, 600.0)
BIN_WEIGHTS = (10.0, 5.0, 3.0, 1.0)


def _state(path):
    def git(*args):
        return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, check=True).stdout
    return git("rev-parse", "--short=7", "HEAD").strip(), git("status", "--porcelain", "--untracked-files=no").splitlines()


def check(path):
    head, changes = _state(path)
    if head != COMMIT:
        raise RuntimeError(f"{path} is at {head}, expected {COMMIT}")
    if changes:
        raise RuntimeError(f"{path} has modified files: {changes[:5]}")


PATH = os.environ["OFFICIAL_REPO"]
check(PATH)
sys.path.insert(0, PATH)

from benchmark_utils.metrics import binned_mae, group_scores  # noqa: E402,F401
from benchmark_utils.streaming import predict_streams  # noqa: E402,F401
