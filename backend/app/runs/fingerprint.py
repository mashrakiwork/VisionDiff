"""Run identity, for caching and for re-run detection.

A Fingerprint answers one question: *was this the same experiment?* Everything
that could change an answer goes in — the Model and its quantisation, the
Dataset's content hash, the decode parameters, and the versions of the three
things that transform data on the way through (the prompt template, the Scorer
registry, image normalisation).

**It identifies the conditions, not the result.** The stronger reading — that a
matching Fingerprint predicts matching numbers — is false, and measurably so:
Gemma 4 26B A4B, sent the identical request twice in a row at ``temperature=0``
with a fixed seed, looped through a 4096-token budget without answering and then
answered correctly in 846. llama.cpp's slot and batch state moves the
floating-point arithmetic enough to change the argmax, so temperature 0 buys
greedy decoding rather than determinism.

That is why a Fingerprint is deliberately *not* unique: a re-run takes the next
``run_seq`` instead of being served from cache, which makes run-to-run variance
measurable rather than invisible. A Verdict resting on a delta smaller than a
Model's own variance is not a finding, and the bootstrap confidence interval in
M4 is the mechanism that says so.

The version constants are the part that is easy to get wrong and expensive to get
wrong. If a Scorer changes behaviour and its registry version does not move, two
Runs with different metrics claim the same Fingerprint, the cache serves one for
the other, and a Comparison silently reports a Verdict about a metric it did not
use. That is why the versions are in the hash rather than merely recorded beside
it.

Note what is deliberately *excluded*: hardware, timestamps, and the LM Studio
build. Those are recorded on the Run for provenance, but they do not enter the
Fingerprint — the same Model over the same Dataset at temperature 0 is the same
experiment whether it ran on a 4080 or a 4090, and folding the GPU in would make
every cache lookup miss.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from app.core.glossary import (
    IMAGE_NORMALIZATION_VERSION,
    PROMPT_TEMPLATE_VERSION,
    SCORER_REGISTRY_VERSION,
)


@dataclass(frozen=True, slots=True)
class RunParameters:
    """Everything that determines a Run's result."""

    model_key: str
    model_variant: str
    dataset_slug: str
    dataset_version: str
    #: The Dataset's own content hash, so an edited answer key changes the
    #: Fingerprint rather than quietly invalidating a cached Run.
    dataset_content_hash: str

    temperature: float
    seed: int
    max_tokens: int
    context_length: int

    #: The rest of the sampler. These are here because leaving them out was a real
    #: bug, not for completeness: a request that sends only ``temperature`` gets
    #: whatever the local LM Studio defaults to for the other four, so two machines
    #: computing the same Fingerprint could decode differently and neither Run
    #: would record why. Sending them explicitly is what makes the Fingerprint's
    #: promise — *would running this again produce the same numbers?* — true across
    #: machines rather than only within one.
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repeat_penalty: float = 1.1

    #: Whether the Model is asked to think before answering, where it supports the
    #: choice. It changes the prompt template, the token spend and the answer, so
    #: it is an experimental condition and belongs in the identity of the
    #: experiment. See :class:`app.core.glossary.ReasoningEffort`.
    reasoning_effort: str = "default"

    prompt_template_version: int = PROMPT_TEMPLATE_VERSION
    scorer_registry_version: int = SCORER_REGISTRY_VERSION
    image_normalization_version: int = IMAGE_NORMALIZATION_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_fingerprint(parameters: RunParameters) -> str:
    """SHA-256 over the canonical rendering of ``parameters``.

    Sorted keys and fixed separators, so the same parameters hash identically on
    any machine and in any Python version — a Fingerprint that depended on dict
    ordering would make two users' caches mutually useless.
    """
    payload = json.dumps(
        parameters.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_comparison_fingerprint(baseline: str, candidate: str) -> str:
    """Identity of a Comparison: both sides' Fingerprints, in role order.

    Order matters and is not sorted away. ``A`` versus ``B`` and ``B`` versus
    ``A`` are the same two Runs but opposite questions — one reports a
    ``REGRESSION`` where the other reports an ``IMPROVEMENT`` — so they must not
    collide in the cache.

    Everything that made each side an experiment is already inside its own
    Fingerprint, including the Dataset's content hash and the decode parameters,
    so nothing further needs to be mixed in here.
    """
    payload = f"{baseline}|{candidate}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def describe(parameters: RunParameters) -> str:
    """One line for a log or a provenance block."""
    model = (
        f"{parameters.model_key}@{parameters.model_variant}"
        if parameters.model_variant
        else parameters.model_key
    )
    return (
        f"{model} over {parameters.dataset_slug}@{parameters.dataset_version} "
        f"(temp={parameters.temperature}, seed={parameters.seed}, "
        f"max_tokens={parameters.max_tokens}, ctx={parameters.context_length}, "
        f"top_k={parameters.top_k}, top_p={parameters.top_p}, min_p={parameters.min_p}, "
        f"repeat_penalty={parameters.repeat_penalty}, "
        f"reasoning_effort={parameters.reasoning_effort})"
    )
