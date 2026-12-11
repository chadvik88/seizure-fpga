"""The C99 baseline matches the committed sample vectors (SPEC.md, Task 10.1)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


def test_c_baseline_matches_sample_vectors(repo_root: Path) -> None:
    binary = repo_root / "cpu_baseline" / "cnn_int"
    compiled = subprocess.run(
        ["make", "-C", str(repo_root / "cpu_baseline"), "cnn_int"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stderr
    assert binary.is_file()
    checked = subprocess.run(
        [str(binary), str(repo_root / "vectors" / "sample")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0, checked.stderr
    assert "exact" in checked.stdout
    binary.unlink()


def test_c_baseline_needs_a_vector_directory(repo_root: Path, tmp_path: Path) -> None:
    binary = tmp_path / "cnn_int"
    compiled = subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            str(binary),
            str(repo_root / "cpu_baseline" / "cnn_int.c"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if compiled.returncode != 0:
        pytest.fail(compiled.stderr)
    missing = subprocess.run([str(binary)], check=False, capture_output=True, text=True)
    assert missing.returncode == 2
    assert "usage" in missing.stderr
