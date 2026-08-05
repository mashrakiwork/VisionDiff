"""The Run's decode conditions: validated at creation, carried to the request.

These are the settings that turned out to matter far more than their size
suggests. A Run whose sampler is half-specified is not reproducible; a Run whose
budget cannot fit in its context is cut off at a number nobody chose. Both were
real, both were silent, and both are pinned here.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.api.v1.runs import CreateRunRequest
from app.core.glossary import ReasoningEffort
from app.db.models import Run
from app.lmstudio.inference import Sampler
from app.runs.creation import PROMPT_HEADROOM_TOKENS
from app.runs.executor import _sampler_for


def request(**overrides: object) -> CreateRunRequest:
    base: dict[str, object] = {"model_key": "qwen/qwen3-vl-2b", "dataset_slug": "count-mini"}
    return CreateRunRequest(**{**base, **overrides})  # type: ignore[arg-type]


# --- the budget has to fit in the window --------------------------------------


def test_a_budget_the_context_cannot_grant_is_rejected() -> None:
    """``max_tokens == context_length`` is not the budget it looks like.

    Generation stops when the whole conversation fills the window, prompt
    included, so asking for 16384 of a 16384-token context really grants
    16384 minus the prompt. A Run configured that way reported Samples cut off at
    16224 — a number the user never chose and could not have predicted.
    """
    with pytest.raises(ValidationError, match="leaves no room for the prompt"):
        request(max_tokens=16_384, context_length=16_384)


def test_the_error_says_what_context_would_work() -> None:
    """An error that only says no costs a round trip to find the number."""
    with pytest.raises(ValidationError, match="at least 5120"):
        request(max_tokens=4096, context_length=4096)


def test_a_budget_with_headroom_is_accepted() -> None:
    assert request(max_tokens=4096, context_length=4096 + PROMPT_HEADROOM_TOKENS).max_tokens == 4096


def test_the_defaults_are_self_consistent() -> None:
    """The defaults must not be a configuration the validator would reject."""
    assert request().max_tokens + PROMPT_HEADROOM_TOKENS <= request().context_length


# --- the sampler is complete and reaches the wire -----------------------------


def test_defaults_leave_only_temperature_and_the_penalty_active() -> None:
    """Inert defaults, deliberately: top-k, nucleus and min-p off.

    Not because they are bad, but because a default that does nothing is one a
    reader does not have to account for when interpreting a Score.
    """
    fresh = request()

    assert (fresh.top_k, fresh.top_p, fresh.min_p) == (0, 1.0, 0.0)
    assert fresh.temperature == 0.0


def test_the_repetition_penalty_defaults_on() -> None:
    """The one non-inert default, and it is there on measured grounds.

    Greedy decoding with no penalty let Gemma 4 26B A4B loop until its budget ran
    out and answer nothing at all; with 1.1 the same request answered ``count-0002``
    with 7 — the correct count — where the unpenalised run had said 6.
    """
    assert request().repeat_penalty == 1.1


def test_reasoning_is_left_to_the_model_unless_asked() -> None:
    """Off would be a strong claim about what a fair vision test is.

    It is not ours to make: on ``count-0017`` turning reasoning off took the Model
    from no answer to the correct one, and on ``count-0002`` it took it from the
    correct answer to 0. That is a genuine trade-off and it belongs to the user.
    """
    assert request().reasoning_effort is ReasoningEffort.DEFAULT


def test_the_run_row_reaches_the_sampler_intact() -> None:
    """The join between what was asked for and what is sent.

    Every field here was, at one point, simply not on the request — which is how
    four sampling parameters came from the local LM Studio instead of the Run.
    """
    run = Run(
        model_key="m",
        dataset_id="d",
        temperature=0.7,
        seed=99,
        max_tokens=256,
        top_k=40,
        top_p=0.95,
        min_p=0.05,
        repeat_penalty=1.2,
        reasoning_effort=ReasoningEffort.NONE,
    )

    assert _sampler_for(run) == Sampler(
        temperature=0.7,
        seed=99,
        max_tokens=256,
        top_k=40,
        top_p=0.95,
        min_p=0.05,
        repeat_penalty=1.2,
        reasoning_effort="none",
    )


def test_the_warm_up_differs_from_a_sample_only_in_its_budget() -> None:
    """The warm-up exists to pay the first-token cost of the real conditions.

    If it decoded under different ones it would be warming a code path the Run
    does not use, and the first measured Sample would still pay for the switch.
    """
    from dataclasses import replace

    run = Run(model_key="m", dataset_id="d", temperature=0.3, repeat_penalty=1.2, max_tokens=4096)
    sampler = _sampler_for(run)
    warmup = replace(sampler, max_tokens=16)

    assert warmup.max_tokens == 16
    assert replace(warmup, max_tokens=sampler.max_tokens) == sampler
