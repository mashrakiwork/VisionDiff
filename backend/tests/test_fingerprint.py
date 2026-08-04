"""A Fingerprint must change when — and only when — the result could change.

Both halves matter. A Fingerprint that misses a difference serves a cached
Comparison that measured something else. One that changes when nothing did makes
the cache useless and the re-run diff meaningless.
"""

from __future__ import annotations

import pytest

from app.core.glossary import (
    IMAGE_NORMALIZATION_VERSION,
    PROMPT_TEMPLATE_VERSION,
    SCORER_REGISTRY_VERSION,
)
from app.runs.fingerprint import RunParameters, compute_fingerprint, describe


def parameters(**overrides: object) -> RunParameters:
    base: dict[str, object] = {
        "model_key": "qwen/qwen3-vl-2b",
        "model_variant": "q4_k_m",
        "dataset_slug": "count-mini",
        "dataset_version": "1.0.0",
        "dataset_content_hash": "a" * 64,
        "temperature": 0.0,
        "seed": 1234,
        "max_tokens": 512,
        "context_length": 8192,
    }
    return RunParameters(**{**base, **overrides})  # type: ignore[arg-type]


def test_identical_parameters_hash_identically() -> None:
    assert compute_fingerprint(parameters()) == compute_fingerprint(parameters())


def test_fingerprint_is_a_sha256_hex_digest() -> None:
    value = compute_fingerprint(parameters())
    assert len(value) == 64
    assert set(value) <= set("0123456789abcdef")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_key", "qwen/qwen3-vl-8b"),
        ("model_variant", "q8_0"),
        ("dataset_slug", "ocr-mini"),
        ("dataset_version", "1.1.0"),
        ("dataset_content_hash", "b" * 64),
        ("temperature", 0.7),
        ("seed", 99),
        ("max_tokens", 256),
        ("context_length", 4096),
        ("top_k", 40),
        ("top_p", 0.95),
        ("min_p", 0.05),
        ("repeat_penalty", 1.0),
        ("reasoning_effort", "none"),
        ("prompt_template_version", PROMPT_TEMPLATE_VERSION + 1),
        ("scorer_registry_version", SCORER_REGISTRY_VERSION + 1),
        ("image_normalization_version", IMAGE_NORMALIZATION_VERSION + 1),
    ],
)
def test_every_field_changes_the_fingerprint(field: str, value: object) -> None:
    """Including the three version constants.

    Those are the ones that would otherwise rot silently: a Scorer changes, the
    hash does not, and a cached Comparison reports a Verdict about a metric it
    never ran.
    """
    assert compute_fingerprint(parameters()) != compute_fingerprint(parameters(**{field: value}))


def test_edited_ground_truth_invalidates_the_fingerprint() -> None:
    """The point of folding the Dataset's content hash in.

    Correcting an answer key must make cached Runs stop matching, rather than
    leaving two Runs that are no longer measuring the same thing sharing an id.
    """
    before = compute_fingerprint(parameters(dataset_content_hash="a" * 64))
    after = compute_fingerprint(parameters(dataset_content_hash="c" * 64))
    assert before != after


def test_hardware_is_deliberately_not_part_of_the_identity() -> None:
    """RunParameters has no hardware field, and that is the design.

    The same Model over the same Dataset at temperature 0 is the same experiment
    on a 4080 or a 4090. Folding the GPU in would make every cache lookup miss.
    """
    assert not any("gpu" in field or "hardware" in field for field in parameters().to_dict())


def test_describe_names_the_model_and_the_dataset() -> None:
    line = describe(parameters())
    assert "qwen/qwen3-vl-2b@q4_k_m" in line
    assert "count-mini@1.0.0" in line
    assert "seed=1234" in line


def test_describe_omits_an_empty_variant() -> None:
    assert "@" not in describe(parameters(model_variant="")).split(" over ")[0]


def test_the_whole_sampler_is_part_of_the_identity() -> None:
    """The gap this closes was invisible rather than wrong-looking.

    Only ``temperature`` and ``seed`` used to be sent, so ``top_k``, ``top_p``,
    ``min_p`` and ``repeat_penalty`` came from the local LM Studio's defaults.
    Two machines could then compute the same Fingerprint, decode differently, and
    have their Runs treated as interchangeable — which is precisely the thing a
    Fingerprint exists to rule out.
    """
    identity = parameters().to_dict()

    for field in ("top_k", "top_p", "min_p", "repeat_penalty", "reasoning_effort"):
        assert field in identity


def test_reasoning_effort_is_part_of_the_identity() -> None:
    """It changes the prompt template, the token spend and the answer.

    Measured on Gemma 4 26B A4B over ``count-0017``: ``default`` (thinking on)
    burned its whole budget and never answered, ``none`` answered correctly in two
    tokens. Two Runs differing only in this are different experiments.
    """
    thinking = compute_fingerprint(parameters(reasoning_effort="default"))
    terse = compute_fingerprint(parameters(reasoning_effort="none"))

    assert thinking != terse
