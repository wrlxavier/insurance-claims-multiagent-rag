"""The pinned embedding-model contract -- [M3-02].

Single source of truth for the embedding model, its revision, the distance
metric, the normalisation decision, and any query/passage prefix. The
embedding pipeline (index side) and [M3-04]'s retriever (query side) both
import this module, so the string a chunk is embedded with and the string a
query is embedded with cannot drift apart. Recorded here, as code, rather
than in a comment -- [M3-04] reads it.

Why these are module constants and not `.env` knobs: the model id, revision,
dimensionality, distance metric, normalisation and prefix together determine
the exact vectors behind a published Recall@k number. Per [M1-09]'s
per-constant rule they are part of the experimental design -- like
``SEED``/``SAMPLE_SIZE`` in ``scripts/sample_parsing_quality.py`` -- and
making them environment-dependent would let a `.env` edit silently change a
published result. ``EMBEDDING_MODEL`` stays in `.env` as the human-facing
name and is cross-checked against ``EMBEDDING_MODEL_ID`` by a test.

Rationale and evidence: docs/EMBEDDINGS.md.
"""

import hashlib
from enum import StrEnum

# Alibaba-NLP/gte-multilingual-base (mGTE, EMNLP 2024 industry track). Chosen
# for evidenced Brazilian-Portuguese retrieval quality (MTEB-PT retrieval
# nDCG@10 76.9; Portuguese is an explicit target language of the mGTE
# training/eval, not incidental). See docs/EMBEDDINGS.md.
EMBEDDING_MODEL_ID = "Alibaba-NLP/gte-multilingual-base"

# Pinned by Hub commit -- NOT the floating ``main`` alias -- so a provider-side
# re-upload cannot silently change the model weights behind an already-published
# number. Commit last modified 2025-07-05; re-confirm before bumping.
#
# The custom ``new`` architecture referenced by ``config.json``'s ``auto_map``
# (``Alibaba-NLP/new-impl``) is vendored locally under
# ``infrastructure.rag._vendored.alibaba_new_impl`` from a verified commit and
# registered via ``infrastructure.rag.new_impl_registry.register_new_impl()``
# before loading, so no remote code is fetched from ``Alibaba-NLP/new-impl``'s
# mutable ``main`` branch. The ``embed`` group's ``transformers`` pin (4.4x
# line) stabilises that vendored RoPE code path.
EMBEDDING_MODEL_REVISION = "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"

# Model card: 768-dim output, 8192-token context window.
EMBEDDING_DIMENSIONS = 768
EMBEDDING_MAX_INPUT_TOKENS = 8192

# gte-multilingual-base uses the custom ``NewModel`` architecture, which is
# vendored locally and registered in ``transformers``' auto registries before
# model load (see ``infrastructure.rag.new_impl_registry``). Keeping
# ``trust_remote_code=False`` prevents Hugging Face from downloading or
# executing mutable code from ``Alibaba-NLP/new-impl``. Security-sensitive --
# a code constant, never `.env`-flippable.
EMBEDDING_TRUST_REMOTE_CODE = False


class DistanceMetric(StrEnum):
    """The vector distance metric, fixed once for index and query side alike."""

    COSINE = "cosine"


# Fixed once. Used identically on both sides:
#   - index: the ``halfvec(768)`` column's ANN index takes ``halfvec_cosine_ops``
#     and queries order by the ``<=>`` (cosine distance) operator
#     ([M3-02] embedding-pipeline PR).
#   - query: [M3-04]'s retriever orders by the same ``<=>``.
DISTANCE_METRIC = DistanceMetric.COSINE

# gte-multilingual-base's own usage examples L2-normalise before comparing
# (``F.normalize(embeddings, p=2, dim=1)`` / ``normalize_embeddings=True``).
# With unit vectors, cosine distance and (1 - inner product) coincide. Both
# stored chunk vectors and query vectors are normalised.
NORMALIZE_EMBEDDINGS = True

# gte-multilingual-base takes NO instruction/prefix on either side: its model
# card embeds queries and documents directly, unlike the E5 family whose card
# mandates ``query:`` / ``passage:``. Kept as explicit constants (not absent)
# so a later swap to a prefix model has exactly one place to set them -- and
# ``format_query`` / ``format_passage`` below are the only formatting path
# either side may use.
QUERY_PREFIX = ""
PASSAGE_PREFIX = ""


def format_query(text: str) -> str:
    """Render a query string exactly as it must be embedded (query side, [M3-04])."""
    return f"{QUERY_PREFIX}{text}"


def format_passage(text: str) -> str:
    """Render a chunk's text exactly as it must be embedded (index side)."""
    return f"{PASSAGE_PREFIX}{text}"


def config_fingerprint() -> str:
    """Digest of every contract value that determines the vectors.

    The embedding cache ([infrastructure.rag.embedding_cache.CachingEmbedder])
    prepends this to its per-text key, so a cached vector can never be served
    under a different model id, revision, dimensionality, distance metric,
    normalisation or prefix than the one it was computed under -- the [M3-02]
    DoD's "most expensive failure mode". [M3-04]'s query-side cache reuses it.

    Reads the module constants at call time (not import time) so a test can
    monkeypatch one and see the fingerprint move.
    """
    payload = "\x00".join(
        (
            EMBEDDING_MODEL_ID,
            EMBEDDING_MODEL_REVISION,
            str(EMBEDDING_DIMENSIONS),
            DISTANCE_METRIC.value,
            str(NORMALIZE_EMBEDDINGS),
            QUERY_PREFIX,
            PASSAGE_PREFIX,
        )
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]
