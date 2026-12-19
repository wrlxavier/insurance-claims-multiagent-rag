"""Unit tests for the vendored ``Alibaba-NLP/new-impl`` registry."""

from __future__ import annotations

import builtins
import hashlib
import importlib
import re
import sys
import types

import pytest

from infrastructure.rag.new_impl_registry import (
    NEW_IMPL_FILE_SHA256,
    NEW_IMPL_MODEL_TYPE,
    NEW_IMPL_REPO_ID,
    NEW_IMPL_REVISION,
    NEW_IMPL_VENDOR_DIR,
    register_new_impl,
)


@pytest.mark.unit
def test_new_impl_contract_constants() -> None:
    assert NEW_IMPL_REPO_ID == "Alibaba-NLP/new-impl"
    assert NEW_IMPL_MODEL_TYPE == "new"
    assert re.fullmatch(r"[0-9a-f]{40}", NEW_IMPL_REVISION) is not None
    assert set(NEW_IMPL_FILE_SHA256) == {"configuration.py", "modeling.py"}


@pytest.mark.unit
def test_vendored_files_match_verified_sha256() -> None:
    for filename, expected_sha256 in NEW_IMPL_FILE_SHA256.items():
        path = NEW_IMPL_VENDOR_DIR / filename
        assert path.is_file(), f"missing vendored file: {path}"
        actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual_sha256 == expected_sha256, (
            f"SHA-256 mismatch for vendored {filename}: "
            f"got {actual_sha256}, expected {expected_sha256}"
        )

    present_py_files = {
        path.name
        for path in NEW_IMPL_VENDOR_DIR.glob("*.py")
        if path.name != "__init__.py"
    }
    assert present_py_files == set(NEW_IMPL_FILE_SHA256)


@pytest.mark.unit
def test_importing_registry_and_vendor_package_is_embed_group_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def block_embed_deps(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch" or name.startswith(("torch.", "transformers")):
            raise AssertionError(f"unexpected eager import: {name}")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", block_embed_deps)
    for mod_name in (
        "infrastructure.rag.new_impl_registry",
        "infrastructure.rag._vendored",
        "infrastructure.rag._vendored.alibaba_new_impl",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    importlib.import_module("infrastructure.rag._vendored.alibaba_new_impl")
    importlib.import_module("infrastructure.rag.new_impl_registry")


@pytest.mark.unit
def test_register_new_impl_registers_all_auto_classes_idempotently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object, object, bool]] = []

    class _FakeAutoRegistry:
        def __init__(self, name: str) -> None:
            self._name = name

        def register(
            self, key: object, value: object, *, exist_ok: bool = False
        ) -> None:
            calls.append((self._name, key, value, exist_ok))

    class _FakeNewConfig:
        pass

    class _FakeNewModel:
        pass

    class _FakeNewForSequenceClassification:
        pass

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoConfig=_FakeAutoRegistry("AutoConfig"),
            AutoModel=_FakeAutoRegistry("AutoModel"),
            AutoModelForSequenceClassification=_FakeAutoRegistry(
                "AutoModelForSequenceClassification"
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "infrastructure.rag._vendored.alibaba_new_impl.configuration",
        types.SimpleNamespace(NewConfig=_FakeNewConfig),
    )
    monkeypatch.setitem(
        sys.modules,
        "infrastructure.rag._vendored.alibaba_new_impl.modeling",
        types.SimpleNamespace(
            NewModel=_FakeNewModel,
            NewForSequenceClassification=_FakeNewForSequenceClassification,
        ),
    )

    register_new_impl()
    register_new_impl()

    expected_one_pass = [
        ("AutoConfig", NEW_IMPL_MODEL_TYPE, _FakeNewConfig, True),
        ("AutoModel", _FakeNewConfig, _FakeNewModel, True),
        (
            "AutoModelForSequenceClassification",
            _FakeNewConfig,
            _FakeNewForSequenceClassification,
            True,
        ),
    ]
    assert calls == expected_one_pass * 2
