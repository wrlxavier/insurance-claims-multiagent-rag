"""Unit tests for report path defaults and --write-docs-report gating."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts import build_clause_tree, extract_text, remove_boilerplate


@pytest.mark.unit
def test_default_report_paths_under_eval_runs() -> None:
    assert extract_text.REPORT_PATH == Path("eval/runs/text_extraction_report.md")
    assert extract_text.DOCS_REPORT_PATH == Path("docs/TEXT_EXTRACTION_REPORT.md")
    assert remove_boilerplate.REPORT_PATH == Path(
        "eval/runs/boilerplate_removal_report.md"
    )
    assert remove_boilerplate.DOCS_REPORT_PATH == Path(
        "docs/BOILERPLATE_REMOVAL_REPORT.md"
    )
    assert build_clause_tree.REPORT_PATH == Path("eval/runs/clause_tree_report.md")
    assert build_clause_tree.DOCS_REPORT_PATH == Path("docs/CLAUSE_TREE_REPORT.md")


@pytest.mark.unit
@pytest.mark.parametrize("write_docs_report", [False, True])
def test_extract_text_gates_docs_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_docs_report: bool,
) -> None:
    report_path = tmp_path / "eval" / "runs" / "text_extraction_report.md"
    docs_report_path = tmp_path / "docs" / "TEXT_EXTRACTION_REPORT.md"
    monkeypatch.setattr(extract_text, "REPORT_PATH", report_path)
    monkeypatch.setattr(extract_text, "DOCS_REPORT_PATH", docs_report_path)
    monkeypatch.setattr(
        extract_text,
        "get_parsing_settings",
        lambda: SimpleNamespace(low_char_page_threshold=100, ocr_dpi=300),
    )
    monkeypatch.setattr(extract_text, "run_extraction", lambda _t, _d: [])
    monkeypatch.setattr(extract_text, "render_report", lambda _r, _t: "extraction\n")

    argv = ["--write-docs-report"] if write_docs_report else []
    extract_text.main(argv)

    assert report_path.read_text(encoding="utf-8") == "extraction\n"
    if write_docs_report:
        assert docs_report_path.read_text(encoding="utf-8") == "extraction\n"
    else:
        assert not docs_report_path.exists()


@pytest.mark.unit
@pytest.mark.parametrize("write_docs_report", [False, True])
def test_remove_boilerplate_gates_docs_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_docs_report: bool,
) -> None:
    report_path = tmp_path / "eval" / "runs" / "boilerplate_removal_report.md"
    docs_report_path = tmp_path / "docs" / "BOILERPLATE_REMOVAL_REPORT.md"
    monkeypatch.setattr(remove_boilerplate, "REPORT_PATH", report_path)
    monkeypatch.setattr(remove_boilerplate, "DOCS_REPORT_PATH", docs_report_path)
    monkeypatch.setattr(
        remove_boilerplate,
        "get_parsing_settings",
        lambda: SimpleNamespace(ocr_dpi=300),
    )
    monkeypatch.setattr(remove_boilerplate, "run_boilerplate_removal", lambda _d: [])
    monkeypatch.setattr(remove_boilerplate, "render_report", lambda _r: "boilerplate\n")

    argv = ["--write-docs-report"] if write_docs_report else []
    remove_boilerplate.main(argv)

    assert report_path.read_text(encoding="utf-8") == "boilerplate\n"
    if write_docs_report:
        assert docs_report_path.read_text(encoding="utf-8") == "boilerplate\n"
    else:
        assert not docs_report_path.exists()


@pytest.mark.unit
@pytest.mark.parametrize("write_docs_report", [False, True])
def test_build_clause_tree_gates_docs_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_docs_report: bool,
) -> None:
    report_path = tmp_path / "eval" / "runs" / "clause_tree_report.md"
    docs_report_path = tmp_path / "docs" / "CLAUSE_TREE_REPORT.md"
    monkeypatch.setattr(build_clause_tree, "REPORT_PATH", report_path)
    monkeypatch.setattr(build_clause_tree, "DOCS_REPORT_PATH", docs_report_path)
    monkeypatch.setattr(
        build_clause_tree,
        "get_parsing_settings",
        lambda: SimpleNamespace(
            clause_tree_orphan_ratio_threshold=0.15,
            clause_max_page_span=10,
            clause_max_char_count=10000,
        ),
    )
    monkeypatch.setattr(
        build_clause_tree,
        "run_clause_segmentation",
        lambda **_kwargs: ([], []),
    )
    monkeypatch.setattr(
        build_clause_tree,
        "render_report",
        lambda _r, *, threshold: f"clause-tree {threshold}\n",
    )

    argv = ["--write-docs-report"] if write_docs_report else []
    build_clause_tree.main(argv)

    assert report_path.read_text(encoding="utf-8") == "clause-tree 0.15\n"
    if write_docs_report:
        assert docs_report_path.read_text(encoding="utf-8") == "clause-tree 0.15\n"
    else:
        assert not docs_report_path.exists()


@pytest.mark.unit
def test_build_clause_tree_checkpoint_mode_skips_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "eval" / "runs" / "clause_tree_report.md"
    docs_report_path = tmp_path / "docs" / "CLAUSE_TREE_REPORT.md"
    seen: list[set[str]] = []
    monkeypatch.setattr(build_clause_tree, "REPORT_PATH", report_path)
    monkeypatch.setattr(build_clause_tree, "DOCS_REPORT_PATH", docs_report_path)
    monkeypatch.setattr(
        build_clause_tree,
        "get_parsing_settings",
        lambda: SimpleNamespace(
            clause_tree_orphan_ratio_threshold=0.15,
            clause_max_page_span=10,
            clause_max_char_count=10000,
        ),
    )
    monkeypatch.setattr(build_clause_tree, "run_checkpoint", seen.append)

    build_clause_tree.main(["--checkpoint-docs", "1, 2", "--write-docs-report"])

    assert seen == [{"1", "2"}]
    assert not report_path.exists()
    assert not docs_report_path.exists()
