"""The real, local :class:`~infrastructure.rag.embedder.Embedder` -- [M3-02].

Loads the pinned ``Alibaba-NLP/gte-multilingual-base`` (see
[infrastructure.rag.embedding_config]) with ``sentence-transformers`` and embeds
in-process: no API, no rate limit, no per-token charge.

``sentence-transformers`` (and its ``torch`` / ``transformers`` dependencies) is
the optional ``embed`` dependency group, deliberately kept out of ``uv sync`` and
CI. Import this module freely -- the heavy import is deferred to
``SentenceTransformerEmbedder.__init__``; only constructing one needs the group
installed (``make embed-chunks`` runs ``uv run --group embed``).
"""

from __future__ import annotations

from collections.abc import Sequence

from infrastructure.rag.embedding_config import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_REVISION,
    EMBEDDING_TRUST_REMOTE_CODE,
    NORMALIZE_EMBEDDINGS,
)
from infrastructure.rag.embedding_pipeline import (
    EMBEDDING_BATCH_SIZE,
    _empty_cuda_cache,
)
from infrastructure.rag.new_impl_registry import register_new_impl


def resolve_embedding_device(device: str | None) -> str | None:
    """Normalize a configured embedding device for ``sentence-transformers``.

    ``None`` and ``"auto"`` both map to ``None`` (auto-select CUDA when
    available, else CPU); concrete device strings such as ``"cpu"``, ``"cuda"``
    or ``"cuda:0"`` pass through unchanged.
    """
    if device is None or device.strip().lower() == "auto":
        return None
    return device


class SentenceTransformerEmbedder:
    """Embed passages/queries with the pinned model, loaded once at construction."""

    def __init__(
        self,
        *,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        device: str | None = None,
        allow_cpu_fallback: bool | None = None,
    ) -> None:
        """Load the pinned model at its pinned revision.

        ``device`` is normalized with :func:`resolve_embedding_device` and
        passed to ``sentence-transformers`` -- ``None`` and ``"auto"`` both
        auto-select (CUDA if available, else CPU); pass ``"cpu"`` or ``"cuda"``
        to force a device.

        When ``allow_cpu_fallback`` is ``None`` (the default), automatic CPU
        fallback on persistent CUDA OOM at ``batch_size=1`` is enabled only for
        automatic device selection (``None`` / ``"auto"``) and disabled when
        the caller explicitly pinned a device.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:  # pragma: no cover - env-dependent
            raise ModuleNotFoundError(
                "sentence-transformers is not installed. It is the optional "
                "`embed` dependency group: run `make embed-chunks` (which uses "
                "`uv run --group embed`) or `uv sync --group embed` first."
            ) from exc

        register_new_impl()
        resolved_device = resolve_embedding_device(device)
        self._batch_size = batch_size
        self._allow_cpu_fallback = (
            resolved_device is None
            if allow_cpu_fallback is None
            else allow_cpu_fallback
        )
        self._model = SentenceTransformer(
            EMBEDDING_MODEL_ID,
            revision=EMBEDDING_MODEL_REVISION,
            trust_remote_code=EMBEDDING_TRUST_REMOTE_CODE,
            device=resolved_device,
        )

    @property
    def device(self) -> str:
        """The torch device the model ended up on, e.g. ``"cpu"`` / ``"cuda:0"``."""
        return str(self._model.device)

    def fallback_to_cpu(self) -> bool:
        """Move the loaded model to CPU when automatic fallback is allowed.

        Returns ``True`` if the model moved from a non-CPU device to CPU, or
        ``False`` if fallback is disabled or the model is already on CPU.
        """
        if not self._allow_cpu_fallback or self.device == "cpu":
            return False
        self._model = self._model.to("cpu")
        _empty_cuda_cache()
        return True

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalised vector per text, in input order."""
        if not texts:
            return []
        raw = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors: list[list[float]] = [[float(value) for value in row] for row in raw]
        bad = [len(vector) for vector in vectors if len(vector) != EMBEDDING_DIMENSIONS]
        if bad:
            raise ValueError(
                f"model returned {bad[0]}-dim vector(s), expected "
                f"{EMBEDDING_DIMENSIONS}"
            )
        return vectors
