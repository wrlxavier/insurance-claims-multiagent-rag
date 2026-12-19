"""Vendored ``Alibaba-NLP/new-impl`` architecture modules.

Verbatim snapshot of ``configuration.py`` and ``modeling.py`` from
``https://huggingface.co/Alibaba-NLP/new-impl`` at commit
``40ced75c3017eb27626c9d4ea981bde21a2662f4`` (Apache-2.0).

Do not import ``configuration`` or ``modeling`` from this ``__init__``: both
depend on ``torch`` / ``transformers`` from the optional ``embed`` dependency
group and must remain lazily imported via
:func:`infrastructure.rag.new_impl_registry.register_new_impl`.
"""
