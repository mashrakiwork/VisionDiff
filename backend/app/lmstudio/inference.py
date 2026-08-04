"""Vision inference over LM Studio's OpenAI-compatible endpoint.

``POST /v1/chat/completions`` with an ``image_url`` part carrying a base64 data
URI. This is the surface LM Studio documents for multimodal input, and the
request and response shapes here were captured from a live instance rather than
read off the docs.

**Streamed, for one reason: time to first token.** A non-streaming call reports
only total latency, which conflates prefill — where the vision encoder does its
work — with decoding. TTFT separates them, and on a vision Model that split is
most of what distinguishes a large image tower from a slow decoder. The stream is
also what makes a Run cancellable partway through a long generation.

Token counts come from the final ``usage`` chunk, which LM Studio emits when
``stream_options.include_usage`` is set (verified against a live server: the
chunk arrives after the last content delta, with an empty ``choices`` array). If
a future build stops sending it, :attr:`InferenceResult.usage_reported` goes
false and the throughput figures are reported as unknown rather than invented.

**The whole sampler goes on every request.** See :class:`Sampler`: an omitted
decode parameter is not a neutral one, it is the local installation's default
silently entering the experiment.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.core.errors import LMStudioApiError, LMStudioUnavailableError
from app.core.logging import get_logger
from app.lmstudio.client import LMStudioClient

log = get_logger(__name__)

#: The chat completions path. Note this is *not* under ``/api/v1`` — the
#: OpenAI-compatible surface sits at the server root.
CHAT_COMPLETIONS_PATH = "/v1/chat/completions"

#: Terminates an SSE stream, per the OpenAI convention LM Studio follows.
_DONE_SENTINEL = "[DONE]"


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """One Model's answer for one Sample, with its timing."""

    text: str
    ttft_ms: float
    """Time to the first content token. Zero when nothing was generated."""

    latency_ms: float
    """Wall clock for the whole request, prefill included."""

    tokens_in: int
    tokens_out: int
    tokens_per_second: float
    """Decode rate: completion tokens over the time after the first token."""

    usage_reported: bool
    """False when the server sent no usage chunk; token figures are then zero."""

    finish_reason: str
    """``stop``, ``length``, … — ``length`` means the reply was cut off."""

    reasoning_text: str = ""
    """Thinking emitted on ``delta.reasoning_content``, kept separate from the answer.

    Reasoning Models stream their working here rather than in ``content``. It is
    captured — not discarded — because when a Model produces 509 reasoning tokens
    and no answer, the reasoning is the only evidence of what happened, and a
    Report that showed an empty string would look like the Model said nothing.
    """

    reasoning_tokens: int = 0

    @property
    def truncated(self) -> bool:
        """The reply hit ``max_tokens`` before the Model finished.

        This is the difference between "the Model got it wrong" and "the Model
        never got to answer". Scoring a truncated reply as a wrong answer would
        make the Comparison a measurement of the token budget: a reasoning Model
        that thinks for 500 tokens scores zero on every Sample while a terse one
        scores normally, and nothing about that is a property of vision.
        """
        return self.finish_reason == "length"


def image_data_uri(path: Path) -> str:
    """A normalised image as a base64 ``data:`` URI.

    Reads the *normalised* file, never the original: both Models must receive
    byte-identical input, and that guarantee is established by
    :func:`app.datasets.media.normalize_image` upstream of here.
    """
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_vision_messages(prompt: str, image_uris: list[str]) -> list[dict[str, Any]]:
    """The prompt template. Version 1: the Sample's prompt, verbatim.

    No system message and no added instructions. The Datasets already state their
    output format ("reply with a single number and nothing else"), and wrapping
    that in coaching of our own would make the Comparison partly a measurement of
    our prompt engineering. Text precedes the images because that ordering is what
    the bundled Datasets were authored against.

    Bumping :data:`app.core.glossary.PROMPT_TEMPLATE_VERSION` is mandatory if this
    changes: it feeds the Run Fingerprint, and a silent edit would make cached
    Runs incomparable with new ones.
    """
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend({"type": "image_url", "image_url": {"url": uri}} for uri in image_uris)
    return [{"role": "user", "content": content}]


@dataclass(frozen=True, slots=True)
class Sampler:
    """Every decode parameter, sent explicitly on every request.

    **All of it is sent even when a value is inert**, and that is the point.
    Sending only ``temperature`` — as this module originally did — leaves
    ``top_k``, ``top_p``, ``min_p`` and ``repeat_penalty`` at whatever the local
    LM Studio happens to default to. Those defaults are per-installation and
    per-Model, they are not reported back, and they change the answer: the same
    Run on another machine could decode differently while claiming the same
    Fingerprint. A parameter that is stated is reproducible; one that is omitted
    is a local setting pretending to be a constant.

    ``repeat_penalty`` defaults to 1.1 rather than 1.0 for a measured reason.
    Greedy decoding with no penalty makes a reasoning Model repeat itself until
    the budget runs out: on ``count-mini`` Sample ``count-0017``, Gemma 4 26B A4B
    at temperature 0 spent 4000 tokens cycling *"Wait, let me look at the bottom
    left again"* and produced no answer at all, where the identical request with
    a 1.1 penalty answered in 239. The penalty is a deterministic function of the
    tokens already generated, so this costs nothing in reproducibility — a
    greedy Run stays a greedy Run, it just terminates.
    """

    temperature: float = 0.0
    seed: int = 0
    max_tokens: int = 512
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repeat_penalty: float = 1.1
    reasoning_effort: str = "default"

    def to_body(self) -> dict[str, Any]:
        """The decode half of a chat-completions request body."""
        body: dict[str, Any] = {
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty,
        }
        # `default` is the one value with no wire representation: it means "do not
        # express an opinion", and the way to not express one is to leave the field
        # out. Sending a string LM Studio does not recognise is a 400 — the
        # supported set is exactly none/minimal/low/medium/high/xhigh — so this
        # cannot be collapsed into "send it and let the server sort it out".
        if self.reasoning_effort and self.reasoning_effort != "default":
            body["reasoning_effort"] = self.reasoning_effort
        return body


async def complete_vision(
    client: LMStudioClient,
    *,
    model_key: str,
    prompt: str,
    image_uris: list[str],
    sampler: Sampler | None = None,
    timeout_s: float | None = None,
) -> InferenceResult:
    """Ask one Model one Sample, streaming the reply.

    Raises :class:`app.core.errors.LMStudioApiError` on a non-200, and
    :class:`app.core.errors.LMStudioUnavailableError` if the server goes away
    mid-Run — which the executor turns into a failed Sample rather than a failed
    Run, so one bad response does not discard forty minutes of GPU time.
    """
    body: dict[str, Any] = {
        "model": model_key,
        "messages": build_vision_messages(prompt, image_uris),
        **(sampler or Sampler()).to_body(),
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    pieces: list[str] = []
    reasoning: list[str] = []
    ttft_s: float | None = None
    usage: dict[str, Any] | None = None
    finish_reason = ""

    started = time.perf_counter()
    try:
        async with client.http.stream(
            "POST",
            CHAT_COMPLETIONS_PATH,
            json=body,
            timeout=timeout_s if timeout_s is not None else client.settings.inference_timeout_s,
        ) as response:
            if response.is_error:
                detail = (await response.aread()).decode("utf-8", "replace")[:400]
                raise LMStudioApiError(
                    f"LM Studio returned {response.status_code} for inference: {detail}"
                )

            async for line in response.aiter_lines():
                chunk = _parse_sse_line(line)
                if chunk is None:
                    continue
                if chunk is _STREAM_END:
                    break

                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]

                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}

                    if piece := delta.get("content"):
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - started
                        pieces.append(piece)

                    # A reasoning Model streams its working here and its answer in
                    # `content`. The first reasoning token is still the first token
                    # the Model produced, so it sets TTFT.
                    if thought := delta.get("reasoning_content"):
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - started
                        reasoning.append(thought)

                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])

    except httpx.ConnectError as exc:
        raise LMStudioUnavailableError(
            "Lost the connection to LM Studio during inference.",
            remedy="Check that LM Studio is still running, then re-run.",
        ) from exc
    except httpx.TimeoutException as exc:
        raise LMStudioUnavailableError(
            f"LM Studio did not answer within {client.settings.inference_timeout_s:.0f}s.",
            remedy="Raise VD_INFERENCE_TIMEOUT_S, or use a smaller model or context.",
        ) from exc

    latency_s = time.perf_counter() - started
    tokens_in = int(usage.get("prompt_tokens", 0)) if usage else 0
    tokens_out = int(usage.get("completion_tokens", 0)) if usage else 0
    details = (usage or {}).get("completion_tokens_details") or {}

    return InferenceResult(
        text="".join(pieces),
        ttft_ms=(ttft_s or 0.0) * 1000,
        latency_ms=latency_s * 1000,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        tokens_per_second=_decode_rate(tokens_out, latency_s, ttft_s),
        usage_reported=usage is not None,
        finish_reason=finish_reason,
        reasoning_text="".join(reasoning),
        reasoning_tokens=int(details.get("reasoning_tokens", 0) or 0),
    )


#: Sentinel distinguishing "stream finished" from "line carried no data".
_STREAM_END: dict[str, Any] = {}


def _parse_sse_line(line: str) -> dict[str, Any] | None:
    """One SSE line to a chunk, ``_STREAM_END``, or ``None`` to skip.

    Keep-alive blanks and comment lines are routine in a long generation, and a
    malformed chunk is skipped rather than allowed to abort a Run that is
    otherwise producing good answers.
    """
    stripped = line.strip()
    if not stripped or not stripped.startswith("data:"):
        return None

    payload = stripped[len("data:") :].strip()
    if payload == _DONE_SENTINEL:
        return _STREAM_END
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        log.debug("inference_chunk_unparsed", payload=payload[:120])
        return None
    return parsed if isinstance(parsed, dict) else None


def _decode_rate(tokens_out: int, latency_s: float, ttft_s: float | None) -> float:
    """Completion tokens per second of decoding.

    Measured after the first token, so prefill — which on a vision Model includes
    encoding the image — is not averaged into the generation rate. Without a
    usage chunk there is no token count and the honest answer is zero.
    """
    if tokens_out <= 0:
        return 0.0
    decode_s = latency_s - (ttft_s or 0.0)
    if decode_s <= 0.001:
        return tokens_out / latency_s if latency_s > 0 else 0.0
    return tokens_out / decode_s
