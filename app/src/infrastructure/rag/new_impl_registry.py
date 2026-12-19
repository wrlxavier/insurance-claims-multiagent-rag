"""Local registration for the vendored ``Alibaba-NLP/new-impl`` architecture.

Both ``Alibaba-NLP/gte-multilingual-base`` (embedder) and
``Alibaba-NLP/gte-multilingual-reranker-base`` (cross-encoder reranker) declare
``"model_type": "new"`` and point their ``config.json`` ``auto_map`` at
``Alibaba-NLP/new-impl`` without a commit SHA. Loading them with
``trust_remote_code=True`` therefore fetches mutable code from
``Alibaba-NLP/new-impl``'s ``main`` branch even when the model-weight revisions
are pinned, and logs a Hugging Face remote-code warning on every startup.

Vendoring the two small Python modules (``configuration.py`` and
``modeling.py``, ~66 KB total) from a verified commit and registering
``NewConfig``, ``NewModel``, and ``NewForSequenceClassification`` with
``transformers``' auto registries lets both checkpoints load with
``trust_remote_code=False`` -- no remote code is downloaded or executed while
the ~1.2 GB model weights remain in the Hugging Face cache volume.

Keep all ``transformers`` / ``torch`` imports deferred inside
:func:`register_new_impl` so importing this module stays free of the optional
``embed`` dependency group.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

NEW_IMPL_REPO_ID = "Alibaba-NLP/new-impl"
NEW_IMPL_REVISION = "40ced75c3017eb27626c9d4ea981bde21a2662f4"
NEW_IMPL_MODEL_TYPE = "new"

NEW_IMPL_VENDOR_DIR = Path(__file__).resolve().parent / "_vendored" / "alibaba_new_impl"

# Verified SHA-256 digests of the verbatim upstream files at NEW_IMPL_REVISION.
NEW_IMPL_FILE_SHA256: Mapping[str, str] = MappingProxyType(
    {
        "configuration.py": (
            "3411088045ffb8a9a0aa9936eae275896b39983a2ee5b08f091b44e6289e4fe4"
        ),
        "modeling.py": (
            "374670b416fcc82f081c9cd28b5fd61c2bd91bbe18eb4798fcc48a81f9c250a0"
        ),
    }
)

_REGISTER_LOCK = threading.Lock()


def register_new_impl() -> None:
    """Register vendored ``new`` architecture classes with ``transformers``.

    Idempotent and thread-safe: calling this before ``SentenceTransformer`` or
    ``CrossEncoder`` lets ``transformers`` resolve ``model_type="new"`` from
    the local vendored classes with ``trust_remote_code=False``.
    """
    with _REGISTER_LOCK:
        from transformers import (
            AutoConfig,
            AutoModel,
            AutoModelForSequenceClassification,
        )

        from infrastructure.rag._vendored.alibaba_new_impl.configuration import (
            NewConfig,
        )
        from infrastructure.rag._vendored.alibaba_new_impl.modeling import (
            NewForSequenceClassification,
            NewModel,
        )

        AutoConfig.register(NEW_IMPL_MODEL_TYPE, NewConfig, exist_ok=True)
        AutoModel.register(NewConfig, NewModel, exist_ok=True)
        AutoModelForSequenceClassification.register(
            NewConfig, NewForSequenceClassification, exist_ok=True
        )
