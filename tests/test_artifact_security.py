from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from healthsense.reporting.artifacts import ArtifactWriter


def test_artifact_writer_rejects_run_and_artifact_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run_id"):
        ArtifactWriter.create(tmp_path, "../escape")
    writer = ArtifactWriter.create(tmp_path, "safe")
    with pytest.raises(ValueError, match="escapes"):
        writer.path("../escape.txt")


def test_artifact_writer_requires_explicit_overwrite(tmp_path: Path) -> None:
    writer = ArtifactWriter.create(tmp_path, "run")
    writer.table("result.csv", pd.DataFrame({"x": [1]}))
    writer.manifest()
    with pytest.raises(FileExistsError, match="--overwrite"):
        ArtifactWriter.create(tmp_path, "run")
    fresh = ArtifactWriter.create(tmp_path, "run", overwrite=True)
    assert not (fresh.root / "result.csv").exists()


def test_checksum_verifier_rejects_traversal_and_duplicate_entries(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "safe.txt").write_text("ok", encoding="utf-8")
    manifest = {
        "artifact_count": 2,
        "files": [
            {"relative_path": "../outside.txt", "size_bytes": 0, "sha256": "0" * 64},
            {"relative_path": "../outside.txt", "size_bytes": 0, "sha256": "0" * 64},
        ],
    }
    (run / "artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_artifacts.py"
    completed = subprocess.run(
        [sys.executable, str(script), str(run)], capture_output=True, text=True, check=False
    )
    assert completed.returncode != 0
    assert "traversal" in completed.stderr


def test_artifact_writer_rejects_symlinked_run_directory(tmp_path: Path) -> None:
    if not hasattr(__import__("os"), "symlink"):
        pytest.skip("symlink support unavailable")
    outside = tmp_path / "outside"
    outside.mkdir()
    run_link = tmp_path / "linked-run"
    try:
        run_link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable in this runtime")
    with pytest.raises(ValueError, match="symlinked"):
        ArtifactWriter.create(tmp_path, "linked-run", overwrite=True)


def test_artifact_writer_atomic_writes_leave_no_temporary_files(tmp_path: Path) -> None:
    writer = ArtifactWriter.create(tmp_path, "atomic")
    writer.text("note.txt", "hello")
    writer.json("state.json", {"ok": True})
    writer.table("table.csv", pd.DataFrame({"x": [1, 2]}))
    assert not list(writer.root.rglob(".*.tmp-*"))


def test_manifest_round_trip_across_operating_systems(tmp_path: Path) -> None:
    writer = ArtifactWriter.create(tmp_path, "portable")
    writer.text("reports/metrics.txt", "example\n")
    manifest_file = writer.manifest()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    entry = manifest["files"][0]
    assert entry["relative_path"] == "reports/metrics.txt"

    entry["relative_path"] = r"reports\metrics.txt"
    entry["sha256"] = entry["sha256"].upper()
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_artifacts.py"
    command = [sys.executable, str(script), str(writer.root)]
    result = subprocess.run(command, capture_output=True, check=True, text=True)
    assert json.loads(result.stdout)["artifact_count"] == 1

    manifest["files"].append({**entry, "relative_path": "reports/metrics.txt"})
    manifest["artifact_count"] = 2
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    result = subprocess.run(command, capture_output=True, check=False, text=True)
    assert result.returncode != 0
    assert "duplicate relative_path" in result.stderr


def test_source_fingerprint_uses_portable_relative_paths(tmp_path: Path) -> None:
    from healthsense.utils.io import sha256_file, sha256_text, tree_fingerprint

    folder = tmp_path / "models"
    folder.mkdir()
    for name in ("alpha.py", "Zeta.py"):
        (folder / name).write_bytes(name.encode())
    expected = "\n".join(
        f"models/{name}:{sha256_file(folder / name)}" for name in ("Zeta.py", "alpha.py")
    )
    assert tree_fingerprint(tmp_path) == sha256_text(expected)
