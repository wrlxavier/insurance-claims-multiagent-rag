#!/usr/bin/env python3
"""Chunk the parsed-clause corpus -- ``build/chunks.{parquet,jsonl}`` -- [M3-01].

Reads every document's clause tree from ``data/cache/clause_trees/`` (this
script never re-segments -- a missing cache means
``scripts/build_clause_tree.py`` has not been run yet, and silently
re-deriving it here would hide that instead of failing loudly, mirroring
``scripts/build_corpus.py``'s own convention). Reuses already-computed LLM
classifications from ``build/parsed_clauses.jsonl`` whenever
``(document_id, clause_id, text_hash)`` matches, so changing runtime
``LLM_MODEL_FAST`` never triggers a cache miss or unexpected API calls on a
warm corpus. Only clauses missing from ``build/parsed_clauses.jsonl`` (or
whose title/text changed) fall back to the cache-backed LLM classifier, which
fails fast on permanent errors (e.g. HTTP 401/402/403) and on exhausted
transient retries unless ``--allow-fallback`` is passed.

Not part of ``make parse`` -- ``build/parsed_clauses.*`` is the frozen
contract M2's golden-set/eval tooling already depends on, and forcing every
``make parse`` run to also chunk would slow that loop for no benefit until
[M3-02] (embeddings) actually consumes ``build/chunks.*``. Run via
``make build-chunks`` after ``make build-clause-tree``.

Writes a regenerable per-document report to ``eval/runs/chunking_report.md``
(gitignored); pass ``--write-docs-report`` to also update the committed
snapshot at ``docs/CHUNKING_REPORT.md``.
"""

import argparse
import hashlib
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

from tqdm import tqdm

from application.ports.clause_classifier import ClauseClassifierPort
from application.use_cases.chunking import CHUNKING_VERSION, chunk_typed_clauses
from application.use_cases.clause_classification import (
    classify_and_enrich_clauses,
    normalize_heading,
)
from application.use_cases.clause_segmentation import CLAUSE_SEGMENTATION_VERSION
from domain.clause_classification import ClauseType, TypeSource
from domain.clause_tree import ClauseTree
from infrastructure.config.llm_client_factory import build_chat_model
from infrastructure.config.settings import get_chunking_settings, get_llm_settings
from infrastructure.llm_errors import is_transient_llm_error
from infrastructure.parsing.clause_tree_caching import (
    clause_tree_cache_path,
    compute_clause_tree_cache_key,
    read_clause_tree_cache,
)
from infrastructure.parsing.corpus_artifact import (
    JSONL_PATH as PARSED_CLAUSES_JSONL_PATH,
)
from infrastructure.parsing.corpus_artifact import read_parsed_clauses_jsonl
from infrastructure.parsing.llm_classification_cache import CachingClauseClassifier
from infrastructure.parsing.llm_classifier import LangchainClauseClassifier
from infrastructure.parsing.manifest import read_manifest
from infrastructure.parsing.rules_loader import load_classification_rules
from infrastructure.rag.chunk_artifact import (
    CHUNKS_JSONL_PATH,
    CHUNKS_MANIFEST_PATH,
    CHUNKS_PARQUET_PATH,
    ChunksBuildManifest,
    utc_now,
    write_chunks_jsonl,
    write_chunks_manifest,
    write_chunks_parquet,
)
from infrastructure.rag.chunk_report import ChunkReportRow, render_chunk_report
from infrastructure.rag.chunk_schema import SCHEMA_VERSION, ChunkRecord, flatten_chunk

MANIFEST_PATH = Path("data/policies/manifest.csv")
RULES_PATH = Path("data/parsing/clause_type_mapping.csv")
LLM_CLASSIFICATION_CACHE_PATH = Path("data/cache/llm_classification/cache.jsonl")
REPORT_PATH = Path("eval/runs/chunking_report.md")
DOCS_REPORT_PATH = Path("docs/CHUNKING_REPORT.md")


def resolve_source(extraction_mode: str) -> Literal["text", "ocr"]:
    """Map the manifest's ``extraction_mode`` to the chunk schema's ``source``.

    Mirrors ``scripts/build_corpus.py``'s ``resolve_source`` exactly: a whole
    document is routed through one extraction path, so this is decided once per
    document, never per clause.
    """
    return "ocr" if extraction_mode == "ocr_required" else "text"


def load_clause_tree(document_id: str, filename: str) -> ClauseTree:
    """Load a document's clause tree from its upstream [M1-04] cache.

    Raises ``FileNotFoundError`` if that cache is missing -- run
    ``scripts/build_clause_tree.py`` first.
    """
    cache_key = compute_clause_tree_cache_key(CLAUSE_SEGMENTATION_VERSION)
    path = clause_tree_cache_path(document_id, cache_key)
    if not path.exists():
        raise FileNotFoundError(
            f"No clause-tree cache for {filename} (document {document_id}) "
            f"at {path}. Run `scripts/build_clause_tree.py` first."
        )
    return read_clause_tree_cache(path)


class _NoClassifier:
    """Guard passed when every clause matched rules or ``parsed_clauses.jsonl``."""

    def classify(self, clause_title: str, clause_text: str) -> tuple[ClauseType, float]:
        raise AssertionError(f"Unexpected LLM classification call for {clause_title!r}")


def clause_content_hash(clause_title: str, clause_text: str) -> str:
    """Hash a clause's title and text so reused classifications stay exact."""
    payload = f"{clause_title}\x00{clause_text}".encode()
    return hashlib.sha256(payload).hexdigest()


def load_preclassified_clauses(
    path: Path,
) -> dict[tuple[str, str, str], tuple[ClauseType, float]]:
    """Index LLM classifications from ``build/parsed_clauses.jsonl`` by content hash.

    Returns an empty dict when ``path`` does not exist yet. Only ``TypeSource.LLM``
    rows with a non-null confidence are indexed: deterministic rules still run
    first inside ``classify_and_enrich_clauses``.
    """
    if not path.exists():
        return {}
    lookup: dict[tuple[str, str, str], tuple[ClauseType, float]] = {}
    for record in read_parsed_clauses_jsonl(path):
        if record.type_source != TypeSource.LLM or record.confidence is None:
            continue
        key = (
            record.document_id,
            record.clause_id,
            clause_content_hash(record.title, record.text),
        )
        lookup[key] = (record.clause_type, record.confidence)
    return lookup


def match_tree_preclassified(
    tree: ClauseTree,
    lookup: Mapping[tuple[str, str, str], tuple[ClauseType, float]],
) -> dict[str, tuple[ClauseType, float]]:
    """Return ``clause_id -> (clause_type, confidence)`` hits for one tree."""
    matched: dict[str, tuple[ClauseType, float]] = {}
    for clause in tree.all_clauses:
        full_text = "\n".join(clause.content_lines)
        key = (
            clause.document_id,
            clause.clause_id,
            clause_content_hash(clause.title, full_text),
        )
        if key in lookup:
            matched[clause.clause_id] = lookup[key]
    return matched


def _matches_any_rule(
    title: str, rules: list[tuple[re.Pattern[str], ClauseType]]
) -> bool:
    normalized_title = normalize_heading(title)
    return any(pattern.search(normalized_title) for pattern, _ in rules)


def _build_default_classifier() -> tuple[ClauseClassifierPort, int]:
    llm_settings = get_llm_settings()
    llm = build_chat_model(
        llm_settings,
        llm_settings.llm_model_fast,
        provider_order=llm_settings.llm_classification_provider_order,
        allow_fallbacks=llm_settings.llm_classification_allow_fallbacks,
    )
    classifier = CachingClauseClassifier(
        LangchainClauseClassifier(llm),
        model=llm_settings.llm_model_fast,
        cache_path=LLM_CLASSIFICATION_CACHE_PATH,
    )
    return classifier, llm_settings.llm_classification_max_workers


def run_build_chunks(
    *,
    allow_fallback: bool = False,
    parsed_clauses_path: Path = PARSED_CLAUSES_JSONL_PATH,
    classifier_factory: Callable[[], tuple[ClauseClassifierPort, int]] | None = None,
) -> tuple[list[ChunkRecord], list[ChunkReportRow]]:
    """Chunk every document's clause tree. Returns (records, report_rows)."""
    manifest_records = read_manifest(MANIFEST_PATH)
    rules = load_classification_rules(RULES_PATH)
    chunking_settings = get_chunking_settings()
    preclassified_lookup = load_preclassified_clauses(parsed_clauses_path)
    build_classifier = classifier_factory or _build_default_classifier
    classifier: ClauseClassifierPort | None = None
    max_workers = 1

    records: list[ChunkRecord] = []
    rows: list[ChunkReportRow] = []
    for entry in tqdm(manifest_records, desc="Documents", unit="doc"):
        document_id = entry["id"]
        filename = entry["filename"]
        source = resolve_source(entry["extraction_mode"])
        tree = load_clause_tree(document_id, filename)
        tree_preclassified = match_tree_preclassified(tree, preclassified_lookup)
        miss_count = sum(
            1
            for clause in tree.all_clauses
            if clause.clause_id not in tree_preclassified
            and not _matches_any_rule(clause.title, rules)
        )
        if miss_count > 0:
            if classifier is None:
                print(
                    f"{filename}: {miss_count} clause(s) unmatched in "
                    f"{parsed_clauses_path}; falling back to LLM classifier."
                )
                classifier, max_workers = build_classifier()
            active_classifier = classifier
            active_max_workers = max_workers
        else:
            active_classifier = _NoClassifier()
            active_max_workers = 1

        typed_clauses = classify_and_enrich_clauses(
            tree,
            manifest_records,
            rules,
            active_classifier,
            max_workers=active_max_workers,
            is_transient=is_transient_llm_error,
            allow_fallback=allow_fallback,
            preclassified=tree_preclassified,
        )
        chunks, report = chunk_typed_clauses(
            typed_clauses,
            min_char_count=chunking_settings.chunk_min_char_count,
            target_char_count=chunking_settings.chunk_target_char_count,
            max_char_count=chunking_settings.chunk_max_char_count,
            sliding_window_overlap_chars=chunking_settings.chunk_sliding_window_overlap_chars,
        )
        records.extend(flatten_chunk(chunk, source=source) for chunk in chunks)
        rows.append(
            ChunkReportRow(
                document_id=document_id,
                filename=filename,
                clause_count=tree.report.clause_count,
                chunk_count=report.chunk_count,
                single_count=report.single_count,
                merged_count=report.merged_count,
                item_boundary_split_count=report.item_boundary_split_count,
                sliding_window_split_count=report.sliding_window_split_count,
                min_char_count=report.min_char_count,
                p50_char_count=report.p50_char_count,
                p90_char_count=report.p90_char_count,
                max_char_count=report.max_char_count,
            )
        )
        print(f"{filename}: chunks={report.chunk_count}")

    return records, rows


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunk the parsed-clause corpus into build/chunks.{parquet,jsonl}."
    )
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help=(
            "Fall back to (ClauseType.OTHER, 0.0) when transient LLM errors "
            "exhaust retries. Permanent errors (e.g. HTTP 401/402/403) always "
            "fail fast."
        ),
    )
    parser.add_argument(
        "--write-docs-report",
        action="store_true",
        help=f"also write the committed {DOCS_REPORT_PATH} snapshot.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Chunk the corpus, writing artifacts under ``build/`` and the report."""
    args = _parse_args(argv)
    records, rows = run_build_chunks(allow_fallback=args.allow_fallback)

    write_chunks_parquet(records, CHUNKS_PARQUET_PATH)
    write_chunks_jsonl(records, CHUNKS_JSONL_PATH)
    report = render_chunk_report(rows)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    written_reports = [REPORT_PATH]
    if args.write_docs_report:
        DOCS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        DOCS_REPORT_PATH.write_text(report, encoding="utf-8")
        written_reports.append(DOCS_REPORT_PATH)
    manifest = ChunksBuildManifest(
        schema_version=SCHEMA_VERSION,
        chunking_version=CHUNKING_VERSION,
        clause_segmentation_version=CLAUSE_SEGMENTATION_VERSION,
        built_at_utc=utc_now(),
        chunk_counts_by_document={row.document_id: row.chunk_count for row in rows},
        total_chunk_count=len(records),
    )
    write_chunks_manifest(manifest, CHUNKS_MANIFEST_PATH)
    report_paths = ", ".join(str(path) for path in written_reports)
    print(
        f"Wrote {len(records)} chunks across {len(rows)} documents to "
        f"{CHUNKS_PARQUET_PATH}, {CHUNKS_JSONL_PATH}, {report_paths}, "
        f"{CHUNKS_MANIFEST_PATH}"
    )


if __name__ == "__main__":
    main()
