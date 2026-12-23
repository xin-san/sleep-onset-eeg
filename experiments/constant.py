"""Baseline: always predict 35 s."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.evaluate import run_cv  # noqa: E402


class Constant:
    def predict(self, X):
        return torch.full((len(X),), 35.0)


if __name__ == "__main__":
    run_cv(lambda train, fold: Constant(), "constant", {"value": 35.0})
