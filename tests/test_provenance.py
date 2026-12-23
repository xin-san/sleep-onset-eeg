import subprocess
import sys
import types

import pytest

from harness import provenance

SCRIPT = provenance.REPO / "experiments" / "constant.py"


def imported(monkeypatch, name, path):
    module = types.ModuleType(name)
    module.__file__ = None if path is None else str(path)
    monkeypatch.setitem(sys.modules, name, module)


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout


def committed(tmp_path, names):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    for name in names:
        (repo / name).write_text("x = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "init")
    return repo


def test_changes_hidden_from_git_status_are_found(tmp_path):
    repo = committed(tmp_path, ["same.py", "assumed.py", "skipped.py"])
    (tmp_path / "outside.py").write_text("y = 1\n")
    (repo / "link.py").symlink_to(tmp_path / "outside.py")
    (repo / ".gitignore").write_text("ignored.py\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "link")
    git(repo, "update-index", "--assume-unchanged", "assumed.py")
    git(repo, "update-index", "--skip-worktree", "skipped.py")
    for name in ("assumed.py", "skipped.py", "ignored.py"):
        (repo / name).write_text("x = 2\n")
    assert git(repo, "status", "--porcelain") == ""
    files = {"same.py", "assumed.py", "skipped.py", "ignored.py", "link.py"}
    assert provenance._not_in_commit(repo, files) == ["assumed.py", "ignored.py", "link.py", "skipped.py"]


@pytest.mark.parametrize("root", ["REPO", "OFFICIAL"])
def test_imported_code_must_match_the_commit(monkeypatch, tmp_path, root):
    repo = committed(tmp_path, ["same.py", "changed.py"])
    for name in ("changed.py", "untracked.py"):
        (repo / name).write_text("x = 2\n")
    (tmp_path / "scratch.py").write_text("x = 1\n")
    monkeypatch.setattr(provenance, root, repo.resolve())
    for path in (repo / "same.py", repo / "changed.py", repo / "untracked.py", tmp_path / "scratch.py"):
        imported(monkeypatch, f"_{path.stem}", path)
    problems = provenance.code_state()["problems"]
    assert {"not in the commit: changed.py", "not in the commit: untracked.py",
            f"code from outside the repo: {tmp_path / 'scratch.py'}"} <= set(problems)
    assert not any("same.py" in p for p in problems)


def test_main_program_must_be_a_file_of_the_repo(monkeypatch):
    problem = "the main program is not a file of this repo"
    assert problem in provenance.code_state()["problems"]
    for path, ok in ((SCRIPT, True), ("<stdin>", False), (None, False)):
        imported(monkeypatch, "__main__", path)
        assert (problem not in provenance.code_state()["problems"]) == ok


def test_libraries_and_modules_without_a_file_are_accepted(monkeypatch):
    import mne  # noqa: F401
    import torch  # noqa: F401
    monkeypatch.chdir(provenance.REPO)
    imported(monkeypatch, "__main__", SCRIPT)
    for i, name in enumerate(("_ops.py", "<stdin>", "no/such/file.py", None)):
        imported(monkeypatch, f"_fake{i}", name)
    problems = provenance.code_state()["problems"]
    assert not any("outside" in p or "main program" in p or "_ops" in p for p in problems)
