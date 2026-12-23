"""Cross-validate the small GRU: ``python experiments/gru_small.py [seed]``."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.evaluate import run_cv  # noqa: E402
from models.train import fit  # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
CONFIG = {"nets": 5, "hidden": 96, "input_dropout": 0.1, "dropout": 0.2, "lr": 2e-3, "weight_decay": 1e-2,
          "epochs": 10, "min_epochs": 3, "batch": 32, "cuts": 3, "start_s": (90, 300), "seed": SEED}


def fit_fn(train, fold):
    return fit(train, {**CONFIG, "seed": SEED * 100 + fold})


if __name__ == "__main__":
    torch.set_num_threads(2)
    run_cv(fit_fn, f"gru-small-seed{SEED}", CONFIG)
