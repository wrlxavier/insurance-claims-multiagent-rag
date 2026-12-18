"""Tests for the corpus-artifacts packaging script."""

from pathlib import Path

import pytest
from scripts.fetch_corpus_artifacts import (
    extract_archive,
    read_expected_checksum,
    verify_checksum,
)
from scripts.package_corpus_artifacts import SOURCE_PATHS, build_archive, write_checksum


@pytest.mark.unit
def test_source_paths_include_build_and_clause_trees() -> None:
    assert SOURCE_PATHS == (
        Path("build"),
        Path("data/cache/clause_trees"),
        Path("data/cache/llm_classification/cache.jsonl"),
        Path("data/cache/boundary_escalation/cache.jsonl"),
        Path("eval/temp/sample_validations"),
    )


@pytest.mark.unit
def test_build_archive_raises_on_missing_source_path(tmp_path: Path) -> None:
    missing = tmp_path / "build"

    with pytest.raises(FileNotFoundError, match="Missing source path"):
        build_archive((missing,), tmp_path / "archive.tar.gz")


@pytest.mark.unit
def test_build_archive_and_checksum_round_trip_through_fetch_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What package_corpus_artifacts packs, fetch_corpus_artifacts must unpack.

    ``build_archive`` uses each source path's own string form as the tar
    arcname, so -- matching real usage, where the script always runs from
    the repo root with relative ``SOURCE_PATHS`` -- this test runs from a
    working directory of ``tmp_path`` with relative paths, not absolute ones.
    """
    monkeypatch.chdir(tmp_path)
    build_dir = Path("build")
    build_dir.mkdir()
    (build_dir / "manifest.json").write_text(
        '{"total_clause_count": 4925}', encoding="utf-8"
    )
    (build_dir / "chunks.jsonl").write_text('{"chunk_id": "c1"}\n', encoding="utf-8")
    (build_dir / "chunks.parquet").write_bytes(b"parquet-bytes")
    (build_dir / "chunks_manifest.json").write_text(
        '{"total_chunk_count": 4540}', encoding="utf-8"
    )
    clause_trees_dir = Path("data/cache/clause_trees")
    clause_trees_dir.mkdir(parents=True)
    (clause_trees_dir / "1__22a706ae67234e9f.parquet").write_bytes(b"tree-bytes")
    cache_file = Path("cache.jsonl")
    cache_file.write_text('{"key": "value"}\n', encoding="utf-8")

    archive_path = Path("dist") / "corpus-artifacts.tar.gz"
    checksum_path = Path("dist") / "corpus-artifacts.sha256"
    build_archive((build_dir, clause_trees_dir, cache_file), archive_path)
    write_checksum(archive_path, checksum_path)

    expected_sha256 = read_expected_checksum(checksum_path)
    verify_checksum(archive_path, expected_sha256)  # does not raise

    dest_dir = Path("dest")
    members = extract_archive(archive_path, dest_dir)

    assert (dest_dir / "build" / "manifest.json").read_text(
        encoding="utf-8"
    ) == '{"total_clause_count": 4925}'
    assert (dest_dir / "build" / "chunks.jsonl").read_text(
        encoding="utf-8"
    ) == '{"chunk_id": "c1"}\n'
    assert (dest_dir / "build" / "chunks.parquet").read_bytes() == b"parquet-bytes"
    assert (dest_dir / "build" / "chunks_manifest.json").read_text(
        encoding="utf-8"
    ) == '{"total_chunk_count": 4540}'
    assert (
        dest_dir / "data" / "cache" / "clause_trees" / "1__22a706ae67234e9f.parquet"
    ).read_bytes() == b"tree-bytes"
    assert (dest_dir / "cache.jsonl").read_text(
        encoding="utf-8"
    ) == '{"key": "value"}\n'
    assert "build/manifest.json" in members
    assert "build/chunks.jsonl" in members
    assert "build/chunks.parquet" in members
    assert "build/chunks_manifest.json" in members
    assert "data/cache/clause_trees/1__22a706ae67234e9f.parquet" in members
