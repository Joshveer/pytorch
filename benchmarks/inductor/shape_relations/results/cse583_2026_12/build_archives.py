"""Reconstruct the exact compiler source pairs used by the evaluation harness."""
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
BASE = "c79633996ebc2114482ae5a4ff3cb409d79a8a9c"
TEAM = "b5a0aeebc6284e63579752d702f4938a17b15e3e"
UPDATE = "7d193ca6f3674aff0998f52a8c4efa49d5daa12f"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE.parents[4])


def build(revision, destination):
    files = git("diff", "--name-only", BASE, revision, "--", "torch").decode().splitlines()
    if len(files) != 11 or not all(name.endswith(".py") for name in files):
        raise ValueError("Expected eleven Inductor source changes")
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for commit in (BASE, revision):
            for name in files:
                if commit == BASE and name.endswith("/shape_relation_fusion.py"):
                    continue
                archive.writestr(f"{commit[:8]}/{name}", git("show", f"{commit}:{name}"))


if __name__ == "__main__":
    build(TEAM, HERE / "compiler.zip")
    for revision in (TEAM, UPDATE):
        build(revision, HERE / "updates" / revision[:8] / "compiler.zip")
