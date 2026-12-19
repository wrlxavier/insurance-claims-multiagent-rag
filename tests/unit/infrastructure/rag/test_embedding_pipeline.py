"""Unit tests for the batched embedding pipeline -- [M3-02].

No live model: the embedder is a hand-written fake, constructor-injected,
matching the fake-chat-model precedent in the [M1-05b]/[M1-04d] tests. The
database-backed half (the resumable cursor, the write path, the interrupt/
resume proof) is covered in tests/integration/test_chunk_embedding.py.
"""

import builtins
import hashlib
import math
import sys
import types
from collections.abc import Sequence

import pytest

from application.use_cases.llm_retry_defaults import DEFAULT_LLM_RETRY_MAX_ATTEMPTS
from infrastructure.rag.embedding_config import EMBEDDING_DIMENSIONS, format_passage
from infrastructure.rag.embedding_pipeline import (
    _cuda_oom_error_types,
    _embed_with_retry,
    _empty_cuda_cache,
    embed_batches,
)


def _unit_vector(text: str) -> list[float]:
    """A deterministic, L2-normalised pseudo-embedding of the right width."""
    digest = hashlib.sha256(text.encode()).digest()
    raw = [digest[i % len(digest)] + 1 for i in range(EMBEDDING_DIMENSIONS)]
    norm = math.sqrt(sum(value * value for value in raw))
    return [value / norm for value in raw]


class FakeEmbedder:
    """Records every ``embed`` call; returns a deterministic vector per text."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [_unit_vector(text) for text in texts]


class FlakyEmbedder:
    """Raises ``RuntimeError`` for the first ``fail_times`` calls, then delegates."""

    def __init__(self, *, fail_times: int) -> None:
        self._remaining = fail_times
        self._inner = FakeEmbedder()
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self._remaining > 0:
            self._remaining -= 1
            raise RuntimeError("transient embed failure")
        return self._inner.embed(texts)


class ShortEmbedder:
    """Returns one fewer vector than asked -- a contract violation to catch."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_unit_vector(text) for text in texts][:-1]


_ITEMS = [(f"1:{i}", f"clause text {i}") for i in range(5)]


@pytest.mark.unit
def test_embed_batches_respects_batch_size() -> None:
    embedder = FakeEmbedder()

    list(embed_batches(_ITEMS, embedder, batch_size=2))

    assert [len(call) for call in embedder.calls] == [2, 2, 1]


@pytest.mark.unit
def test_embed_batches_covers_every_chunk_exactly_once() -> None:
    embedder = FakeEmbedder()

    seen: dict[str, list[float]] = {}
    for batch in embed_batches(_ITEMS, embedder, batch_size=2):
        for chunk_id, vector in batch.items():
            assert chunk_id not in seen  # nothing duplicated across batches
            seen[chunk_id] = vector

    assert set(seen) == {chunk_id for chunk_id, _ in _ITEMS}
    assert all(len(vector) == EMBEDDING_DIMENSIONS for vector in seen.values())


@pytest.mark.unit
def test_embed_batches_embeds_the_formatted_passage() -> None:
    embedder = FakeEmbedder()

    list(embed_batches(_ITEMS, embedder, batch_size=10))

    # `format_passage` is the one formatting path the index and query sides
    # share; assert the embedder sees its output, not the raw text.
    assert embedder.calls == [[format_passage(text) for _, text in _ITEMS]]


@pytest.mark.unit
def test_embed_batches_rejects_a_wrong_vector_count() -> None:
    with pytest.raises(ValueError, match="4 vectors for 5 texts"):
        list(embed_batches(_ITEMS, ShortEmbedder(), batch_size=5))


@pytest.mark.unit
def test_retry_succeeds_after_transient_failures() -> None:
    slept: list[float] = []
    embedder = FlakyEmbedder(fail_times=2)

    vectors = _embed_with_retry(embedder, ["a", "b"], sleep=slept.append)

    assert len(vectors) == 2
    assert len(embedder.calls) == 3  # two failures, then success
    assert slept == [5.0, 5.0]


@pytest.mark.unit
def test_retry_reraises_after_exhausting_attempts() -> None:
    slept: list[float] = []
    embedder = FlakyEmbedder(fail_times=99)

    with pytest.raises(RuntimeError, match="transient embed failure"):
        _embed_with_retry(embedder, ["a"], sleep=slept.append)

    assert len(embedder.calls) == DEFAULT_LLM_RETRY_MAX_ATTEMPTS
    assert slept == [5.0] * (DEFAULT_LLM_RETRY_MAX_ATTEMPTS - 1)


@pytest.mark.unit
def test_embed_batches_propagates_an_exhausted_retry() -> None:
    with pytest.raises(RuntimeError, match="transient embed failure"):
        list(
            embed_batches(
                _ITEMS,
                FlakyEmbedder(fail_times=99),
                batch_size=2,
                sleep=lambda _: None,
            )
        )


class _FakeCudaOomError(RuntimeError):
    """Stand-in for ``torch.cuda.OutOfMemoryError`` (no torch import)."""


class _OomAboveBatchEmbedder:
    """Raises ``_FakeCudaOomError`` whenever a call exceeds ``max_batch``."""

    def __init__(self, *, max_batch: int, allow_cpu_fallback: bool = False) -> None:
        self._max_batch = max_batch
        self._allow_cpu_fallback = allow_cpu_fallback
        self.device = "cuda:0"
        self.call_sizes: list[int] = []
        self.fallback_calls = 0

    def fallback_to_cpu(self) -> bool:
        self.fallback_calls += 1
        if not self._allow_cpu_fallback or self.device == "cpu":
            return False
        self.device = "cpu"
        return True

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.call_sizes.append(len(texts))
        if self.device != "cpu" and len(texts) > self._max_batch:
            raise _FakeCudaOomError(f"OOM at batch {len(texts)}")
        return [_unit_vector(text) for text in texts]


@pytest.mark.unit
def test_retry_bypasses_non_retryable_errors_without_sleeping() -> None:
    slept: list[float] = []
    embedder = _OomAboveBatchEmbedder(max_batch=0)

    with pytest.raises(_FakeCudaOomError):
        _embed_with_retry(
            embedder,
            ["a", "b"],
            sleep=slept.append,
            non_retryable=(_FakeCudaOomError,),
        )

    assert embedder.call_sizes == [2]
    assert slept == []


@pytest.mark.unit
def test_embed_batches_halves_batch_size_on_oom_and_keeps_reduced_size() -> None:
    items = [(f"1:{i}", f"clause text {i}") for i in range(66)]
    embedder = _OomAboveBatchEmbedder(max_batch=1)
    slept: list[float] = []
    cleared = 0

    def clear_cache() -> None:
        nonlocal cleared
        cleared += 1

    batches = list(
        embed_batches(
            items,
            embedder,
            batch_size=64,
            sleep=slept.append,
            oom_error_types=(_FakeCudaOomError,),
            empty_cuda_cache=clear_cache,
        )
    )

    # First batch halves 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1; no retries/sleeps.
    assert embedder.call_sizes[:7] == [64, 32, 16, 8, 4, 2, 1]
    # Remaining 65 items stay at batch_size=1 without re-trying 64.
    assert embedder.call_sizes[7:] == [1] * 65
    assert cleared == 6
    assert slept == []
    assert len(batches) == 66
    merged = {k: v for batch in batches for k, v in batch.items()}
    assert set(merged) == {chunk_id for chunk_id, _ in items}


@pytest.mark.unit
def test_embed_batches_halves_tail_batch_using_actual_sub_batch_size() -> None:
    items = [(f"1:{i}", f"text {i}") for i in range(3)]
    embedder = _OomAboveBatchEmbedder(max_batch=1)
    cleared = 0

    def clear_cache() -> None:
        nonlocal cleared
        cleared += 1

    batches = list(
        embed_batches(
            items,
            embedder,
            batch_size=64,
            oom_error_types=(_FakeCudaOomError,),
            empty_cuda_cache=clear_cache,
        )
    )

    assert embedder.call_sizes == [3, 1, 1, 1]
    assert cleared == 1
    assert len(batches) == 3


@pytest.mark.unit
def test_embed_batches_falls_back_to_cpu_after_batch_size_one_oom() -> None:
    items = [(f"1:{i}", f"text {i}") for i in range(5)]
    embedder = _OomAboveBatchEmbedder(max_batch=0, allow_cpu_fallback=True)
    cleared = 0

    def clear_cache() -> None:
        nonlocal cleared
        cleared += 1

    batches = list(
        embed_batches(
            items,
            embedder,
            batch_size=4,
            oom_error_types=(_FakeCudaOomError,),
            empty_cuda_cache=clear_cache,
        )
    )

    # 4 -> 2 -> 1 -> CPU fallback restores configured batch_size=4 -> 4, 1.
    assert embedder.call_sizes == [4, 2, 1, 4, 1]
    assert embedder.fallback_calls == 1
    assert embedder.device == "cpu"
    assert cleared == 3
    merged = {k: v for batch in batches for k, v in batch.items()}
    assert set(merged) == {chunk_id for chunk_id, _ in items}


@pytest.mark.unit
def test_embed_batches_reraises_oom_at_batch_size_one_without_cpu_fallback() -> None:
    embedder = _OomAboveBatchEmbedder(max_batch=0, allow_cpu_fallback=False)

    with pytest.raises(_FakeCudaOomError):
        list(
            embed_batches(
                [(f"1:{i}", f"text {i}") for i in range(2)],
                embedder,
                batch_size=2,
                oom_error_types=(_FakeCudaOomError,),
                empty_cuda_cache=lambda: None,
            )
        )

    assert embedder.call_sizes == [2, 1]
    assert embedder.fallback_calls == 1
    assert embedder.device == "cuda:0"


@pytest.mark.unit
def test_embed_batches_rejects_non_positive_batch_size() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        list(embed_batches(_ITEMS, FakeEmbedder(), batch_size=0))


@pytest.mark.unit
def test_torch_helpers_use_lazy_import(monkeypatch: pytest.MonkeyPatch) -> None:
    cleared = 0

    def empty_cache() -> None:
        nonlocal cleared
        cleared += 1

    fake_cuda = types.SimpleNamespace(
        OutOfMemoryError=_FakeCudaOomError,
        is_available=lambda: True,
        empty_cache=empty_cache,
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=fake_cuda))

    assert _cuda_oom_error_types() == (_FakeCudaOomError,)
    _empty_cuda_cache()
    assert cleared == 1


@pytest.mark.unit
def test_torch_helpers_no_op_when_torch_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    assert _cuda_oom_error_types() == ()
    _empty_cuda_cache()
