"""Does the recorded commit contain the code that ran?

The main program and every imported module have to match the commit, or come from an installed package
or the pinned official repo. This guards against accidents: it compares the files on disk when a run
starts and ends, and does not see code run with ``exec`` or ``runpy``."""

import os
import site
import subprocess
import sys
import sysconfig
from pathlib import Path

from harness import official

REPO = Path(__file__).resolve().parent.parent
OFFICIAL = Path(official.PATH).resolve()
LIBRARIES = [root for root in {Path(p).resolve() for p in (
    sys.prefix, sys.base_prefix, site.getusersitepackages(), *sysconfig.get_paths().values())}
    if not REPO.is_relative_to(root)]


def _git(repo, *args):
    return os.fsdecode(subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True).stdout)


def _inside(path, root):
    """``path`` relative to ``root``, or None. A symlink counts by its own place, not by its target's."""
    for candidate in (Path(os.path.abspath(path)), Path(path).resolve()):
        if candidate.is_relative_to(root):
            return candidate.relative_to(root).as_posix()
    return None


def _not_in_commit(repo, files):
    """Compares contents: ``git status`` misses ignored files, skip-worktree flags and symlink targets."""
    files = sorted(files)
    if not files:
        return []
    head = {}
    for entry in _git(repo, "ls-tree", "-r", "-z", "HEAD").split("\0")[:-1]:
        meta, path = entry.split("\t", 1)
        head[path] = meta.split()[2]
    now = _git(repo, "hash-object", "--", *files).split()
    return [f for f, blob in zip(files, now) if head.get(f) != blob]


def code_state():
    """The commit, and every reason why it does not describe the code in use."""
    problems = []
    names = [getattr(module, "__file__", None) for module in list(sys.modules.values())]
    loaded = {f for f in names if isinstance(f, str) and Path(f).is_file()
              and not any(_inside(f, root) for root in LIBRARIES)}
    for root in (REPO, OFFICIAL):
        own = {f for f in loaded if _inside(f, root)}
        problems += [f"not in the commit: {f}" for f in _not_in_commit(root, {_inside(f, root) for f in own})]
        loaded -= own
    problems += [f"code from outside the repo: {f}" for f in sorted(loaded)]
    main = getattr(sys.modules["__main__"], "__file__", None)
    if not main or not Path(main).is_file() or not _inside(main, REPO):
        problems.append("the main program is not a file of this repo")
    return {"commit": _git(REPO, "rev-parse", "HEAD").strip(), "problems": problems}
