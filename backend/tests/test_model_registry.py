"""The shipped Model Registry, exercised as the file that actually ships.

Every other test here builds its own fixture. This one deliberately loads
``data/model_registry.yaml`` itself, because the failures worth catching are in
that file rather than in the twenty lines that parse it: a key typed with the
wrong publisher produces a download that fails several minutes in with a message
about a model nobody asked for, and a duplicate key produces two cards for one
model, one of which is wrong.

What no test can check is the fact underneath an entry — whether a model really
accepts images. That is verified by hand against the publisher's model card
before the entry is written, per size, and the file records how. What a test
*can* check is that nothing reaches the catalog without making the claim, so the
one failure mode this project has actually hit — a family-level vision claim
applied to a size that does not have the encoder — has to be a deliberate lie in
the YAML rather than an omission.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.lmstudio.registry import REGISTRY_PATH, RegistryModel, load_registry

#: ``publisher/model-name``. This is LM Studio's own key format — verified
#: against `GET /api/v1/models`, which reports installed models under exactly
#: these keys — and it is what `lms get` resolves.
KEY_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*$")


@pytest.fixture(scope="module")
def models() -> list[RegistryModel]:
    registry = load_registry()
    assert registry.models, f"the shipped registry at {REGISTRY_PATH} loaded empty"
    return registry.models


def test_every_key_is_unique(models: list[RegistryModel]) -> None:
    """Two entries for one key means one of the two cards is telling a lie."""
    keys = [model.key for model in models]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    assert not duplicates


def test_every_key_is_shaped_like_an_lm_studio_key(models: list[RegistryModel]) -> None:
    """A malformed key fails at download time, minutes after the click."""
    assert [m.key for m in models if not KEY_PATTERN.match(m.key)] == []


def test_every_entry_carries_the_facts_a_card_renders(models: list[RegistryModel]) -> None:
    """Params, size, publisher, year and licence — the whole card, no blanks.

    A blank renders as an em dash, which reads as "unknown" when it actually
    means "nobody filled it in".
    """
    incomplete = [
        model.key
        for model in models
        if not (
            model.params
            and model.download_gb > 0
            and model.family_id
            and model.family_name
            and model.publisher
            and model.released
            and model.license_name
            and model.license_name != "unknown"
        )
    ]
    assert incomplete == []


def test_a_size_named_something_other_than_its_parameter_count_says_so(
    models: list[RegistryModel],
) -> None:
    """`display_size` is the name; `params` is the count. Both are always set.

    They are the same string for almost every model, and the exception is what
    this guards: Gemma 4's E2B carries 5.1B weights, so a card built from the
    count would say *Gemma 4 5.1B* until the download finished and *Gemma 4 E2B*
    afterwards.
    """
    assert [model.key for model in models if not model.display_size] == []

    named = {model.key: model.display_size for model in models if model.variant}
    assert named == {"google/gemma-4-e2b": "E2B", "google/gemma-4-e4b": "E4B"}


def test_the_catalog_is_not_one_publisher(models: list[RegistryModel]) -> None:
    """A single-publisher catalog cannot answer the question the tool exists for.

    Comparing two sizes of one family measures scaling. Comparing two families
    measures the thing someone opens VisionDiff to find out, and that needs the
    download list to offer more than one.
    """
    assert len({model.publisher for model in models}) >= 3


def test_something_small_enough_for_a_consumer_gpu_is_offered(
    models: list[RegistryModel],
) -> None:
    """A catalog of 30B models is a catalog of models most machines cannot run.

    Eight gigabytes of download is roughly the ceiling for a comfortable fit
    beside a second model's worth of headroom on a 16 GB card, which is the
    hardware this was built against.
    """
    assert [model.key for model in models if model.download_gb <= 8.0]


def test_a_rejected_entry_does_not_reach_the_catalog(tmp_path: Path) -> None:
    """The one guarantee the loader itself makes: no `vision: true`, no entry.

    Written against the parser rather than the shipped file, because the shipped
    file is not allowed to contain the case being tested.
    """
    path = tmp_path / "registry.yaml"
    path.write_text(
        "version: 1\n"
        "families:\n"
        "  - id: f\n"
        "    name: F\n"
        "    publisher: P\n"
        "    released: '2026'\n"
        "    license: MIT\n"
        "    models:\n"
        "      - key: p/sees\n"
        "        params: 4B\n"
        "        download_gb: 2.0\n"
        "        vision: true\n"
        "      - key: p/blind\n"
        "        params: 1B\n"
        "        download_gb: 0.8\n",
        encoding="utf-8",
    )

    keys = [model.key for model in load_registry(path).models]
    assert keys == ["p/sees"]
