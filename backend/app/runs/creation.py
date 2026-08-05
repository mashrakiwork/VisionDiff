"""The conditions a Run executes under, and how a Run row is built from them.

Shared by the two endpoints that create Runs — ``POST /runs`` and
``POST /comparisons`` — because a Comparison is exactly two Runs and both sides
must execute under *identical* conditions. Duplicating the field definitions in
the two request schemas would let them drift, and a Candidate silently given a
larger token budget than its Baseline would not be a comparison at all.

The prose explaining *why* each default is what it is stays on the fields, since
that is where a reader meets them.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ModelNotFoundError, ModelNotVisionCapableError
from app.core.glossary import ReasoningEffort, Role, RunStatus
from app.db.models import Dataset, Run
from app.lmstudio.client import LMStudioClient
from app.lmstudio.schemas import ModelRecord
from app.runs.fingerprint import RunParameters, compute_fingerprint

#: Generation budget per Sample.
#:
#: Sized for reasoning Models, not for the answer. A terse Model spends two tokens
#: replying "4"; Gemma 4 26B A4B spends three to five hundred thinking first and
#: then answers. At the old budget of 512 it was cut off mid-thought on 75 of 120
#: Samples, every one of which scored zero — so the Comparison was measuring
#: whether a Model's reasoning fitted in the budget rather than whether it could
#: see. The budget has to clear the *slowest thinker*, not the average answer.
#:
#: It costs nothing when unused: generation stops at the stop token, so a Model
#: that answers in two tokens takes exactly as long as it did before.
DEFAULT_MAX_TOKENS = 4096

#: Tokens reserved for the prompt when checking ``max_tokens`` against
#: ``context_length``.
#:
#: The budget and the context are separate numbers, and the second bounds the
#: first: generation stops when the *whole* conversation fills the window, so a
#: Run at ``max_tokens = context_length`` really has ``context_length - prompt``.
#: Asking for 16384 of a 16384 window silently became 16227, which shows up as a
#: Sample cut off at a number the user never chose.
#:
#: 1024 rather than a measured figure because the prompt cost is not knowable
#: here — it depends on the Model's vision encoder, which tokenises the same image
#: to 157 on Gemma 4 26B and 284 on Qwen3-VL-2B. This is a sanity bound against
#: an impossible request, not an accounting of one.
PROMPT_HEADROOM_TOKENS = 1024


class RunConditions(BaseModel):
    """Decode parameters. Every field here feeds the Fingerprint."""

    model_config = ConfigDict(protected_namespaces=())

    #: The defaults are the reproducible ones — temperature 0 and a fixed seed.
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = Field(default=1234)
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1, le=32_768)
    context_length: int = Field(default=16_384, ge=512, le=1_048_576)

    #: The rest of the sampler. Defaulted *inert* — no top-k, no nucleus, no
    #: minimum probability — so the only knobs with an effect are the two a reader
    #: can reason about. Inert is not the same as absent: these are sent on every
    #: request, because omitting them hands the decision to whatever the local
    #: LM Studio defaults to and leaves no record of what ran.
    top_k: int = Field(default=0, ge=0, le=500)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)

    #: 1.1, not 1.0, and this one is a measured default rather than a neutral one.
    #: Greedy decoding with no penalty lets a reasoning Model loop until its budget
    #: is gone: Gemma 4 26B A4B answered ``count-0002`` with 6 after 2249 tokens
    #: without it and 7 — the correct count — after 1802 with it, and on
    #: ``count-0017`` it produced no answer whatsoever inside 16k tokens. A run
    #: that returns nothing is not a measurement, and a penalty is a deterministic
    #: function of the tokens already emitted, so this buys termination without
    #: costing reproducibility. Set it to 1.0 to disable.
    repeat_penalty: float = Field(default=1.1, ge=1.0, le=2.0)

    #: Whether the Model thinks first. ``default`` sends nothing and lets the Model
    #: decide; see :class:`app.core.glossary.ReasoningEffort`.
    reasoning_effort: ReasoningEffort = ReasoningEffort.DEFAULT

    @model_validator(mode="after")
    def _budget_fits_in_context(self) -> RunConditions:
        """Reject a budget the context cannot actually grant.

        Caught here rather than clamped, because clamping would run the Run under
        conditions the user did not choose and record those conditions in the
        Fingerprint as though they had.
        """
        if self.max_tokens + PROMPT_HEADROOM_TOKENS > self.context_length:
            raise ValueError(
                f"max_tokens {self.max_tokens} leaves no room for the prompt in a "
                f"{self.context_length}-token context. Lower the budget, or raise "
                f"the context to at least {self.max_tokens + PROMPT_HEADROOM_TOKENS}."
            )
        return self


async def resolve_vision_model(model_key: str) -> ModelRecord:
    """The Model as LM Studio reports it, refusing anything that cannot see.

    Enforced in the backend so no UI path can route a text-only Model into a
    Comparison — the same guarantee the catalog filter makes, made where it
    cannot be bypassed.
    """
    async with LMStudioClient() as client:
        record = await client.get_model(model_key)

    if record is None:
        raise ModelNotFoundError(
            f"Model '{model_key}' is not downloaded.",
            remedy="Download it from the Models page first.",
        )
    if not record.is_vision:
        raise ModelNotVisionCapableError(
            f"'{record.display_name or record.key}' cannot accept images.",
            remedy="Pick a vision-capable model.",
        )
    return record


async def build_run(
    session: AsyncSession,
    *,
    record: ModelRecord,
    dataset: Dataset,
    conditions: RunConditions,
    comparison_id: str | None = None,
    role: Role | None = None,
) -> Run:
    """A queued Run row, fingerprinted and sequenced. Added to the session, not committed.

    The Model's identity is snapshotted onto the Run rather than referenced,
    because a Model can be deleted from disk and re-downloaded at a different
    quantisation, and a historical Report must still say exactly what it
    measured.
    """
    parameters = RunParameters(
        model_key=record.key,
        model_variant=record.variant,
        dataset_slug=dataset.slug,
        dataset_version=dataset.version,
        dataset_content_hash=dataset.content_hash,
        temperature=conditions.temperature,
        seed=conditions.seed,
        max_tokens=conditions.max_tokens,
        context_length=conditions.context_length,
        top_k=conditions.top_k,
        top_p=conditions.top_p,
        min_p=conditions.min_p,
        repeat_penalty=conditions.repeat_penalty,
        reasoning_effort=str(conditions.reasoning_effort),
    )
    fingerprint = compute_fingerprint(parameters)

    # Re-runs never overwrite: each gets the next run_seq, which is what makes
    # run-to-run non-determinism measurable rather than invisible.
    previous = (
        await session.execute(
            select(func.count()).select_from(Run).where(Run.fingerprint == fingerprint)
        )
    ).scalar_one()

    run = Run(
        fingerprint=fingerprint,
        run_seq=int(previous) + 1,
        comparison_id=comparison_id,
        role=role,
        dataset_id=dataset.id,
        model_key=record.key,
        model_variant=record.variant,
        model_display_name=record.display_name,
        model_publisher=record.publisher,
        model_quantization=record.quantization,
        model_params=record.params,
        model_size_bytes=record.size_bytes,
        temperature=conditions.temperature,
        seed=conditions.seed,
        max_tokens=conditions.max_tokens,
        context_length=conditions.context_length,
        top_k=conditions.top_k,
        top_p=conditions.top_p,
        min_p=conditions.min_p,
        repeat_penalty=conditions.repeat_penalty,
        reasoning_effort=conditions.reasoning_effort,
        status=RunStatus.QUEUED,
    )
    session.add(run)
    return run
