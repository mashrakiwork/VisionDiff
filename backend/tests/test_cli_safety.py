"""Guards around the one destructive operation VisionDiff performs.

Deleting a Model removes real files. These tests pin the containment rule: a path
is only ever removed if it resolves *inside* a known LM Studio models root, no
matter what LM Studio reported.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.errors import ModelNotFoundError
from app.lmstudio import cli
from app.lmstudio.cli import _is_strictly_within, _is_within, _resolve_within_roots


@pytest.fixture
def fake_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    models = tmp_path / ".lmstudio" / "models"
    hub = tmp_path / ".lmstudio" / "hub" / "models"
    models.mkdir(parents=True)
    hub.mkdir(parents=True)
    roots = [models, hub]
    monkeypatch.setattr(cli, "_model_roots", lambda: roots)
    return roots


def test_resolves_relative_path_in_primary_root(fake_roots: list[Path]) -> None:
    target = fake_roots[0] / "publisher" / "repo"
    target.mkdir(parents=True)

    assert _resolve_within_roots("publisher/repo") == target.resolve()


def test_resolves_into_secondary_hub_root(fake_roots: list[Path]) -> None:
    target = fake_roots[1] / "google" / "gemma-4-26b-a4b-qat"
    target.mkdir(parents=True)

    assert _resolve_within_roots("google/gemma-4-26b-a4b-qat") == target.resolve()


def test_gguf_file_path_resolves_to_its_repo_directory(fake_roots: list[Path]) -> None:
    """A Model reported as a file identifies the repo that contains it.

    Removing only the .gguf would strip the weights but strand the metadata,
    leaving LM Studio with a half-present Model.
    """
    repo = fake_roots[0] / "unsloth" / "DeepSeek-GGUF"
    repo.mkdir(parents=True)
    (repo / "model-00001-of-00003.gguf").write_bytes(b"stub")

    resolved = _resolve_within_roots("unsloth/DeepSeek-GGUF/model-00001-of-00003.gguf")

    assert resolved == repo.resolve()


def test_traversal_outside_roots_is_refused(fake_roots: list[Path], tmp_path: Path) -> None:
    outside = tmp_path / "precious"
    outside.mkdir()

    with pytest.raises(ModelNotFoundError):
        _resolve_within_roots("../../precious")

    assert outside.exists()


def test_absolute_path_outside_roots_is_refused(fake_roots: list[Path], tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere" / "model"
    outside.mkdir(parents=True)

    with pytest.raises(ModelNotFoundError):
        _resolve_within_roots(str(outside))

    assert outside.exists()


def test_nonexistent_path_is_refused(fake_roots: list[Path]) -> None:
    with pytest.raises(ModelNotFoundError):
        _resolve_within_roots("publisher/never-downloaded")


def test_loose_file_in_root_never_resolves_to_the_root(fake_roots: list[Path]) -> None:
    """The catastrophic case.

    A Model stored as a bare file directly in a models root has the root itself as
    its parent. Resolving to it and deleting would wipe every Model on the machine,
    so containment is strict and the file itself is returned instead.
    """
    loose = fake_roots[0] / "solo.gguf"
    loose.write_bytes(b"stub")

    assert _resolve_within_roots("solo.gguf") == loose.resolve()
    assert fake_roots[0].exists()


@pytest.mark.parametrize(
    ("child", "expected"),
    [("models/pub/repo", True), ("models", True), ("other/pub", False)],
)
def test_is_within_includes_the_root_itself(tmp_path: Path, child: str, expected: bool) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (tmp_path / "other" / "pub").mkdir(parents=True)
    (root / "pub" / "repo").mkdir(parents=True)

    assert _is_within(tmp_path / child, root) is expected


@pytest.mark.parametrize(
    ("child", "expected"),
    [("models/pub/repo", True), ("models", False), ("other/pub", False)],
)
def test_is_strictly_within_excludes_the_root(tmp_path: Path, child: str, expected: bool) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (tmp_path / "other" / "pub").mkdir(parents=True)
    (root / "pub" / "repo").mkdir(parents=True)

    assert _is_strictly_within(tmp_path / child, root) is expected
