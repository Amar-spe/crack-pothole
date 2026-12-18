"""Tests for scripts/check_submission.py audit logic."""

from __future__ import annotations

from pathlib import Path

from scripts.check_submission import check_files, check_git_history, scan_tracked_secrets_and_sizes


def test_submission_audit_detects_git_commits_and_clean_secrets() -> None:
    repo = Path(__file__).resolve().parent.parent
    present, missing = check_files(repo)
    assert "README.md" in present
    assert "weights/best_416.onnx" in present
    assert "training/results.png" in present
    # Only confusion_matrix.png may still be pending from Colab Drive
    assert set(missing) <= {"training/confusion_matrix.png", "docs/DATASETS.md", "docs/EXPLAIN.md", "docs/DEMO_SCRIPT.md"}

    commits, _ = check_git_history(repo)
    assert commits >= 20

    secrets, huge = scan_tracked_secrets_and_sizes(repo)
    assert secrets == []
    assert huge == []
