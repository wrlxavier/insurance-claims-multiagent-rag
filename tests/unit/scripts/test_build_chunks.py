"""Unit tests for scripts/build_chunks.py -- issue #155."""

from __future__ import annotations

from pathlib import Path

import httpx2
import openai
import pytest
from scripts import build_chunks

from domain.clause_classification import ClauseType, TypeSource
from domain.clause_tree import (
    Clause,
    ClauseTree,
    ClauseTreeReport,
    HeadingConvention,
)
from infrastructure.parsing.clause_schema import SCHEMA_VERSION, ParsedClauseRecord
from infrastructure.parsing.corpus_artifact import write_parsed_clauses_jsonl


def _clause(
    clause_id: str,
    title: str,
    text: str,
    *,
    document_id: str = "1",
) -> Clause:
    return Clause(
        document_id=document_id,
        clause_id=clause_id,
        path=clause_id.split(":", maxsplit=1)[-1],
        numbering_label="1.",
        title=title,
        convention=HeadingConvention.NUMBERED_DECIMAL,
        depth=1,
        parent_id=None,
        child_ids=(),
        content_lines=(text,),
        page_start=1,
        page_end=1,
    )


def _tree(clauses: tuple[Clause, ...], *, document_id: str = "1") -> ClauseTree:
    return ClauseTree(
        document_id=document_id,
        filename="doc.pdf",
        roots=clauses,
        all_clauses=clauses,
        report=ClauseTreeReport(
            document_id, "doc.pdf", len(clauses), 1, 0, 10, 0.0, "text", ()
        ),
    )


def _parsed_record(
    clause_id: str,
    title: str,
    text: str,
    *,
    clause_type: ClauseType = ClauseType.COVERAGE,
    type_source: TypeSource = TypeSource.LLM,
    confidence: float | None = 0.95,
    document_id: str = "1",
) -> ParsedClauseRecord:
    return ParsedClauseRecord(
        schema_version=SCHEMA_VERSION,
        clause_id=clause_id,
        document_id=document_id,
        parent_id=None,
        path=clause_id.split(":", maxsplit=1)[-1],
        title=title,
        text=text,
        clause_type=clause_type,
        type_source=type_source,
        confidence=confidence,
        bundle_section=None,
        page_start=1,
        page_end=1,
        source="text",
        boundary_source="deterministic",
        susep_process="15414.000000/2024-00",
        insurer="Seguradora",
        cnpj="12345678000199",
        product_line="CASCO",
        indemnity_regime="VD",
        filing_year="2024",
    )


@pytest.mark.unit
def test_load_preclassified_clauses_missing_file_returns_empty(tmp_path: Path) -> None:
    assert build_chunks.load_preclassified_clauses(tmp_path / "missing.jsonl") == {}


@pytest.mark.unit
def test_load_preclassified_clauses_indexes_only_llm_rows_with_confidence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "parsed_clauses.jsonl"
    write_parsed_clauses_jsonl(
        [
            _parsed_record(
                "1:a",
                "Title A",
                "Body A",
                clause_type=ClauseType.COVERAGE,
                type_source=TypeSource.LLM,
                confidence=0.9,
            ),
            _parsed_record(
                "1:b",
                "Title B",
                "Body B",
                clause_type=ClauseType.EXCLUSION,
                type_source=TypeSource.RULE,
                confidence=1.0,
            ),
            _parsed_record(
                "1:c",
                "Title C",
                "Body C",
                clause_type=ClauseType.CONDITION,
                type_source=TypeSource.LLM,
                confidence=None,
            ),
        ],
        path,
    )

    lookup = build_chunks.load_preclassified_clauses(path)

    assert lookup == {
        ("1", "1:a", build_chunks.clause_content_hash("Title A", "Body A")): (
            ClauseType.COVERAGE,
            0.9,
        )
    }


@pytest.mark.unit
def test_match_tree_preclassified_checks_title_and_text(tmp_path: Path) -> None:
    path = tmp_path / "parsed_clauses.jsonl"
    write_parsed_clauses_jsonl(
        [
            _parsed_record("1:same", "Title", "Body", clause_type=ClauseType.COVERAGE),
            _parsed_record(
                "1:text-changed", "Title", "Old body", clause_type=ClauseType.COVERAGE
            ),
            _parsed_record(
                "1:title-changed", "Old title", "Body", clause_type=ClauseType.COVERAGE
            ),
        ],
        path,
    )
    lookup = build_chunks.load_preclassified_clauses(path)
    tree = _tree(
        (
            _clause("1:same", "Title", "Body"),
            _clause("1:text-changed", "Title", "New body"),
            _clause("1:title-changed", "New title", "Body"),
        )
    )

    matched = build_chunks.match_tree_preclassified(tree, lookup)

    assert matched == {"1:same": (ClauseType.COVERAGE, 0.95)}


@pytest.mark.unit
def test_run_build_chunks_reuses_parsed_clauses_without_calling_llm_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsed_path = tmp_path / "parsed_clauses.jsonl"
    write_parsed_clauses_jsonl(
        [
            _parsed_record(
                "1:1",
                "Condições Gerais",
                "Texto suficiente da cláusula para gerar um chunk válido.",
                clause_type=ClauseType.CONDITION,
                confidence=0.91,
            )
        ],
        parsed_path,
    )
    tree = _tree(
        (
            _clause(
                "1:1",
                "Condições Gerais",
                "Texto suficiente da cláusula para gerar um chunk válido.",
            ),
        )
    )
    manifest = [
        {
            "id": "1",
            "filename": "doc.pdf",
            "extraction_mode": "text",
            "susep_process": "15414.000000/2024-00",
            "insurer": "Seguradora",
            "cnpj": "12345678000199",
            "product_line": "CASCO",
            "indemnity_regime": "VD",
            "process_year": "2024",
        }
    ]
    monkeypatch.setattr(build_chunks, "read_manifest", lambda _path: manifest)
    monkeypatch.setattr(build_chunks, "load_classification_rules", lambda _path: [])
    monkeypatch.setattr(build_chunks, "load_clause_tree", lambda _doc_id, _fn: tree)

    def _forbidden_factory() -> tuple[object, int]:
        raise AssertionError("classifier_factory must not be called on full hit")

    records, rows = build_chunks.run_build_chunks(
        parsed_clauses_path=parsed_path,
        classifier_factory=_forbidden_factory,  # type: ignore[arg-type]
    )

    assert len(records) == 1
    assert records[0].clause_type == ClauseType.CONDITION
    assert records[0].type_source == TypeSource.LLM
    assert records[0].confidence == 0.91
    assert len(rows) == 1


@pytest.mark.unit
def test_run_build_chunks_fails_fast_on_http_402_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = _tree((_clause("1:1", "Condições Gerais", "Texto da cláusula."),))
    manifest = [
        {
            "id": "1",
            "filename": "doc.pdf",
            "extraction_mode": "text",
            "susep_process": "15414.000000/2024-00",
            "insurer": "Seguradora",
            "cnpj": "12345678000199",
            "product_line": "CASCO",
            "indemnity_regime": "VD",
            "process_year": "2024",
        }
    ]
    monkeypatch.setattr(build_chunks, "read_manifest", lambda _path: manifest)
    monkeypatch.setattr(build_chunks, "load_classification_rules", lambda _path: [])
    monkeypatch.setattr(build_chunks, "load_clause_tree", lambda _doc_id, _fn: tree)

    class _PaymentRequiredClassifier:
        def __init__(self) -> None:
            self.call_count = 0

        def classify(
            self, clause_title: str, clause_text: str
        ) -> tuple[ClauseType, float]:
            self.call_count += 1
            request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat")
            response = httpx2.Response(402, request=request)
            raise openai.APIStatusError(
                "Payment Required", response=response, body=None
            )

    classifier = _PaymentRequiredClassifier()

    with pytest.raises(openai.APIStatusError, match="Payment Required"):
        build_chunks.run_build_chunks(
            parsed_clauses_path=tmp_path / "missing.jsonl",
            classifier_factory=lambda: (classifier, 1),
        )

    assert classifier.call_count == 1


@pytest.mark.unit
def test_main_does_not_write_outputs_when_build_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    parquet_path = tmp_path / "chunks.parquet"
    manifest_path = tmp_path / "chunks_manifest.json"
    report_path = tmp_path / "chunking_report.md"
    docs_report_path = tmp_path / "CHUNKING_REPORT.md"
    monkeypatch.setattr(build_chunks, "CHUNKS_JSONL_PATH", chunks_path)
    monkeypatch.setattr(build_chunks, "CHUNKS_PARQUET_PATH", parquet_path)
    monkeypatch.setattr(build_chunks, "CHUNKS_MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(build_chunks, "REPORT_PATH", report_path)
    monkeypatch.setattr(build_chunks, "DOCS_REPORT_PATH", docs_report_path)

    def _boom(*, allow_fallback: bool = False) -> tuple[list[object], list[object]]:
        assert allow_fallback is False
        raise RuntimeError("HTTP 402")

    monkeypatch.setattr(build_chunks, "run_build_chunks", _boom)

    with pytest.raises(RuntimeError, match="HTTP 402"):
        build_chunks.main([])

    assert not chunks_path.exists()
    assert not parquet_path.exists()
    assert not manifest_path.exists()
    assert not report_path.exists()
    assert not docs_report_path.exists()


@pytest.mark.unit
def test_parse_args_allow_fallback_flag() -> None:
    assert build_chunks._parse_args([]).allow_fallback is False
    assert build_chunks._parse_args(["--allow-fallback"]).allow_fallback is True


@pytest.mark.unit
def test_report_paths_default_to_eval_runs() -> None:
    assert build_chunks.REPORT_PATH == Path("eval/runs/chunking_report.md")
    assert build_chunks.DOCS_REPORT_PATH == Path("docs/CHUNKING_REPORT.md")


@pytest.mark.unit
@pytest.mark.parametrize("write_docs_report", [False, True])
def test_main_gates_docs_report_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_docs_report: bool,
) -> None:
    chunks_path = tmp_path / "build" / "chunks.jsonl"
    parquet_path = tmp_path / "build" / "chunks.parquet"
    manifest_path = tmp_path / "build" / "chunks_manifest.json"
    report_path = tmp_path / "eval" / "runs" / "chunking_report.md"
    docs_report_path = tmp_path / "docs" / "CHUNKING_REPORT.md"
    monkeypatch.setattr(build_chunks, "CHUNKS_JSONL_PATH", chunks_path)
    monkeypatch.setattr(build_chunks, "CHUNKS_PARQUET_PATH", parquet_path)
    monkeypatch.setattr(build_chunks, "CHUNKS_MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(build_chunks, "REPORT_PATH", report_path)
    monkeypatch.setattr(build_chunks, "DOCS_REPORT_PATH", docs_report_path)
    monkeypatch.setattr(
        build_chunks,
        "run_build_chunks",
        lambda *, allow_fallback=False: ([], []),
    )
    monkeypatch.setattr(build_chunks, "write_chunks_parquet", lambda _r, _p: None)
    monkeypatch.setattr(build_chunks, "write_chunks_jsonl", lambda _r, _p: None)
    monkeypatch.setattr(build_chunks, "write_chunks_manifest", lambda _m, _p: None)
    monkeypatch.setattr(build_chunks, "render_chunk_report", lambda _rows: "report\n")

    argv = ["--write-docs-report"] if write_docs_report else []
    build_chunks.main(argv)

    assert report_path.read_text(encoding="utf-8") == "report\n"
    if write_docs_report:
        assert docs_report_path.read_text(encoding="utf-8") == "report\n"
    else:
        assert not docs_report_path.exists()
