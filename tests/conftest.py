import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness import evaluate, provenance  # noqa: E402


@pytest.fixture
def out(monkeypatch, tmp_path):
    """Runs write here."""
    folder = tmp_path / "run"
    folder.mkdir()
    monkeypatch.setattr(evaluate, "run_dir", lambda name: folder)
    return folder


@pytest.fixture
def clean_code(monkeypatch):
    """Under pytest the main program is pytest, which `code_state` rightly reports."""
    monkeypatch.setattr(provenance, "code_state", lambda: {"commit": "0" * 40, "problems": []})
