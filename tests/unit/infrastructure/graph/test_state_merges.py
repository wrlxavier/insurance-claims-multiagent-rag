"""State merges for the agent graph, including the parallel fan-in [M4-01].

The DoD asks for "reducers for fields written by parallel nodes so the fan-in
has defined semantics rather than a race", tested "including the parallel
case". The faithful test drives a real ``StateGraph`` with two branches
writing the same channel in one superstep.
"""

from datetime import UTC, datetime, timedelta
from typing import Annotated, TypedDict

import pytest
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph

from domain.verdict import Verdict
from infrastructure.graph.state import (
    AuditEvent,
    ClaimState,
    CompatibilityAssessment,
    ConsistencyReport,
    append_audit_events,
)


def _event(
    node: str, *, action: str = "run", timestamp: datetime | None = None
) -> AuditEvent:
    if timestamp is None:
        return AuditEvent(node=node, action=action)
    return AuditEvent(node=node, action=action, timestamp=timestamp)


# --- the reducer as a pure function ----------------------------------------


@pytest.mark.unit
def test_append_audit_events_concatenates_accumulated_first() -> None:
    left = [_event("a")]
    right = [_event("b")]

    merged = append_audit_events(left, right)

    assert [e.node for e in merged] == ["a", "b"]


@pytest.mark.unit
def test_append_audit_events_handles_empty_sides() -> None:
    only = [_event("a")]

    assert append_audit_events([], only) == only
    assert append_audit_events(only, []) == only
    assert append_audit_events([], []) == []


@pytest.mark.unit
def test_append_audit_events_does_not_mutate_its_inputs() -> None:
    left = [_event("a")]
    right = [_event("b")]

    append_audit_events(left, right)

    assert len(left) == 1
    assert len(right) == 1


@pytest.mark.unit
def test_append_audit_events_sorts_parallel_events_chronologically() -> None:
    t0 = datetime(2026, 12, 18, 4, 13, 10, tzinfo=UTC)
    compat = _event(
        "compatibility", action="assess", timestamp=t0 + timedelta(seconds=9)
    )
    consist_det = _event(
        "consistency",
        action="deterministic_checks",
        timestamp=t0 + timedelta(seconds=4),
    )
    consist_sem = _event(
        "consistency",
        action="semantic_judgement",
        timestamp=t0 + timedelta(seconds=4, microseconds=32),
    )
    scan = _event("injection_scan", action="skipped_disabled", timestamp=t0)

    # Simulate LangGraph folding branches in route order: compatibility, then
    # consistency, then injection_scan.
    merged = append_audit_events([compat], [consist_det, consist_sem])
    merged = append_audit_events(merged, [scan])

    assert [(e.node, e.action) for e in merged] == [
        ("injection_scan", "skipped_disabled"),
        ("consistency", "deterministic_checks"),
        ("consistency", "semantic_judgement"),
        ("compatibility", "assess"),
    ]


@pytest.mark.unit
def test_append_audit_events_preserves_order_on_equal_timestamps() -> None:
    same_ts = datetime(2026, 12, 18, 4, 13, 10, tzinfo=UTC)
    left = [_event("intake", action="extract_entities", timestamp=same_ts)]
    right = [_event("clarification", action="generate_questions", timestamp=same_ts)]

    merged = append_audit_events(left, right)

    assert [e.node for e in merged] == ["intake", "clarification"]


# --- the parallel fan-in through a real StateGraph -----------------------


def _build_parallel_graph() -> object:
    def assess(state: ClaimState) -> dict[str, object]:
        return {
            "compatibility": CompatibilityAssessment(
                verdict=Verdict.COMPATIBLE,
                reasoning="ok",
                citations=[],
                confidence=0.6,
            ),
            "audit_trail": [_event("assess")],
        }

    def consistency(state: ClaimState) -> dict[str, object]:
        return {
            "consistency": ConsistencyReport(signals=[]),
            "audit_trail": [_event("consistency")],
        }

    graph = StateGraph(ClaimState)
    graph.add_node("assess", assess)
    graph.add_node("consistency", consistency)
    graph.add_edge(START, "assess")
    graph.add_edge(START, "consistency")
    graph.add_edge("assess", END)
    graph.add_edge("consistency", END)
    return graph.compile()


@pytest.mark.unit
def test_parallel_branches_both_land_in_the_audit_trail() -> None:
    out = _build_parallel_graph().invoke(  # type: ignore[attr-defined]
        {"claim_id": "c1", "raw_claim_text": "bati o carro no portao"}
    )

    assert len(out["audit_trail"]) == 2
    assert {e.node for e in out["audit_trail"]} == {"assess", "consistency"}


@pytest.mark.unit
def test_parallel_branches_write_their_disjoint_fields_without_clobbering() -> None:
    out = _build_parallel_graph().invoke(  # type: ignore[attr-defined]
        {"claim_id": "c1", "raw_claim_text": "bati o carro no portao"}
    )

    assert out["compatibility"] is not None
    assert out["consistency"] is not None
    assert out["claim_id"] == "c1"


@pytest.mark.unit
def test_parallel_branches_sort_chronologically_through_state_graph() -> None:
    t0 = datetime(2026, 12, 18, 4, 13, 10, tzinfo=UTC)

    def slow_compatibility(state: ClaimState) -> dict[str, object]:
        return {
            "compatibility": CompatibilityAssessment(
                verdict=Verdict.COMPATIBLE,
                reasoning="ok",
                citations=[],
                confidence=0.6,
            ),
            "audit_trail": [
                _event(
                    "compatibility",
                    action="assess",
                    timestamp=t0 + timedelta(seconds=5),
                )
            ],
        }

    def fast_consistency(state: ClaimState) -> dict[str, object]:
        return {
            "consistency": ConsistencyReport(signals=[]),
            "audit_trail": [
                _event("consistency", action="deterministic_checks", timestamp=t0)
            ],
        }

    graph = StateGraph(ClaimState)
    graph.add_node("compatibility", slow_compatibility)
    graph.add_node("consistency", fast_consistency)
    graph.add_edge(START, "compatibility")
    graph.add_edge(START, "consistency")
    graph.add_edge("compatibility", END)
    graph.add_edge("consistency", END)

    out = graph.compile().invoke(
        {"claim_id": "c1", "raw_claim_text": "bati o carro no portao"}
    )

    assert [e.node for e in out["audit_trail"]] == ["consistency", "compatibility"]


@pytest.mark.unit
def test_a_shared_channel_without_a_reducer_races() -> None:
    # Why audit_trail carries a reducer: the same concurrent write to a plain
    # channel is a hard error, not a silent last-writer-wins.
    class _Racy(TypedDict, total=False):
        seen: list[str]
        # audit_trail keeps its reducer so only `seen` is the racy channel
        audit_trail: Annotated[list[AuditEvent], append_audit_events]

    def one(state: _Racy) -> dict[str, object]:
        return {"seen": ["one"]}

    def two(state: _Racy) -> dict[str, object]:
        return {"seen": ["two"]}

    graph = StateGraph(_Racy)
    graph.add_node("one", one)
    graph.add_node("two", two)
    graph.add_edge(START, "one")
    graph.add_edge(START, "two")
    graph.add_edge("one", END)
    graph.add_edge("two", END)
    compiled = graph.compile()

    with pytest.raises(InvalidUpdateError):
        compiled.invoke({})
