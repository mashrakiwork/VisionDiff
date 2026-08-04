"""Vision inference against LM Studio's OpenAI-compatible endpoint.

The streamed chunks below are verbatim captures from a live LM Studio server
answering a real Sample from ``count-mini``. That matters more here than
anywhere else in the suite: the whole reason this module streams rather than
making a plain request is to measure time to first token and to read the usage
chunk, and a hand-invented stream shape would prove neither.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from app.core.config import Settings
from app.core.errors import LMStudioApiError, LMStudioUnavailableError
from app.core.glossary import ReasoningEffort
from app.lmstudio.client import LMStudioClient
from app.lmstudio.inference import (
    CHAT_COMPLETIONS_PATH,
    Sampler,
    build_vision_messages,
    complete_vision,
    image_data_uri,
)

BASE_URL = "http://127.0.0.1:1234"


@pytest.fixture
def settings() -> Settings:
    return Settings(lmstudio_base_url=BASE_URL, lmstudio_api_token="")


#: Captured from a live server. Note the final chunk: `choices` is empty and
#: `usage` carries the token counts, which only appear because the request sets
#: `stream_options.include_usage`.
CAPTURED_STREAM = (
    'data: {"id":"chatcmpl-x","object":"chat.completion.chunk","model":"qwen/qwen3-vl-2b",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":"3"},"finish_reason":null}]}\n\n'
    'data: {"id":"chatcmpl-x","object":"chat.completion.chunk","model":"qwen/qwen3-vl-2b",'
    '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    'data: {"id":"chatcmpl-x","object":"chat.completion.chunk","model":"qwen/qwen3-vl-2b",'
    '"choices":[],"usage":{"prompt_tokens":284,"completion_tokens":2,"total_tokens":286}}\n\n'
    "data: [DONE]\n\n"
)


def stream_response(body: str, status: int = 200) -> httpx.Response:
    return httpx.Response(
        status, headers={"content-type": "text/event-stream"}, content=body.encode()
    )


# --- prompt template ----------------------------------------------------------


def test_prompt_template_sends_the_sample_prompt_verbatim() -> None:
    """Version 1 adds nothing of its own — no system message, no coaching.

    The Datasets already state their output format; wrapping that in extra
    instructions would make the Comparison partly a measurement of our prompt
    engineering rather than of the Models.
    """
    messages = build_vision_messages("How many red circles?", ["data:image/png;base64,AAA"])

    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    text, image = messages[0]["content"]
    assert text == {"type": "text", "text": "How many red circles?"}
    assert image["type"] == "image_url"
    assert image["image_url"]["url"].startswith("data:image/png;base64,")


def test_prompt_template_carries_every_image() -> None:
    messages = build_vision_messages("Compare these.", ["data:a", "data:b"])
    assert [part["type"] for part in messages[0]["content"]] == ["text", "image_url", "image_url"]


def test_image_data_uri_encodes_the_file(tmp_path: object) -> None:
    from pathlib import Path

    path = Path(str(tmp_path)) / "tiny.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n")

    assert image_data_uri(path) == "data:image/png;base64,iVBORw0KGgo="


# --- streaming ----------------------------------------------------------------


@respx.mock
async def test_reads_text_and_token_counts_from_the_stream(settings: Settings) -> None:
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=stream_response(CAPTURED_STREAM)
    )

    async with LMStudioClient(settings) as client:
        result = await complete_vision(
            client, model_key="qwen/qwen3-vl-2b", prompt="How many?", image_uris=["data:x"]
        )

    assert result.text == "3"
    assert result.tokens_in == 284
    assert result.tokens_out == 2
    assert result.usage_reported is True
    assert result.finish_reason == "stop"
    assert result.ttft_ms > 0
    assert result.latency_ms >= result.ttft_ms


@respx.mock
async def test_request_asks_for_usage_and_fixes_the_decode_parameters(
    settings: Settings,
) -> None:
    """Without `stream_options`, no usage chunk arrives and throughput is unknown."""
    route = respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=stream_response(CAPTURED_STREAM)
    )

    async with LMStudioClient(settings) as client:
        await complete_vision(
            client,
            model_key="m",
            prompt="p",
            image_uris=["data:x"],
            sampler=Sampler(temperature=0.0, seed=1234, max_tokens=512),
        )

    body = json.loads(route.calls[0].request.read())
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["temperature"] == 0.0
    assert body["seed"] == 1234
    assert body["max_tokens"] == 512


@respx.mock
async def test_every_sampling_parameter_is_sent_not_left_to_the_server(
    settings: Settings,
) -> None:
    """The bug this guards against produced no error and no log line.

    Sending only ``temperature`` left ``top_k``, ``top_p``, ``min_p`` and
    ``repeat_penalty`` at whatever the local LM Studio defaulted to. The Run then
    claimed a Fingerprint it could not honour on another machine, and nothing
    anywhere recorded which values had actually applied.
    """
    route = respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=stream_response(CAPTURED_STREAM)
    )

    async with LMStudioClient(settings) as client:
        await complete_vision(
            client,
            model_key="m",
            prompt="p",
            image_uris=["data:x"],
            sampler=Sampler(top_k=40, top_p=0.95, min_p=0.05, repeat_penalty=1.15),
        )

    body = json.loads(route.calls[0].request.read())
    assert body["top_k"] == 40
    assert body["top_p"] == 0.95
    assert body["min_p"] == 0.05
    assert body["repeat_penalty"] == 1.15


def test_repeat_penalty_defaults_above_one() -> None:
    """1.0 is not a safe default, it is a hang.

    Measured on Gemma 4 26B A4B at temperature 0: without a penalty it looped
    "Wait, let me look at the bottom left again" for its entire 4000-token budget
    and returned no answer at all. With 1.1 the same greedy request answered in
    239 tokens. A default that reliably produces nothing is not neutral.
    """
    assert Sampler().repeat_penalty > 1.0


@respx.mock
@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        ("default", None),
        ("", None),
        ("none", "none"),
        ("high", "high"),
    ],
)
async def test_reasoning_effort_is_sent_only_when_chosen(
    settings: Settings, effort: str, expected: str | None
) -> None:
    """``default`` means "say nothing", which is not the same as sending a value.

    LM Studio rejects anything outside ``none|minimal|low|medium|high|xhigh`` with
    a 400, so "default" cannot be passed through and left for the server to
    interpret — it has to be the absence of the field.
    """
    route = respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=stream_response(CAPTURED_STREAM)
    )

    async with LMStudioClient(settings) as client:
        await complete_vision(
            client,
            model_key="m",
            prompt="p",
            image_uris=["data:x"],
            sampler=Sampler(reasoning_effort=effort),
        )

    body = json.loads(route.calls[0].request.read())
    assert body.get("reasoning_effort") == expected


def test_every_reasoning_effort_value_is_one_lm_studio_accepts() -> None:
    """Pinned to the server's own list, which it states verbatim when refusing one:
    *"Supported values: none, minimal, low, medium, high, xhigh"*. ``default`` is
    ours and never goes on the wire."""
    on_the_wire = {e.value for e in ReasoningEffort} - {ReasoningEffort.DEFAULT.value}

    assert on_the_wire == {"none", "minimal", "low", "medium", "high", "xhigh"}


@respx.mock
async def test_missing_usage_chunk_reports_unknown_rather_than_zero(settings: Settings) -> None:
    """A future LM Studio that stops sending usage must not fabricate a rate."""
    without_usage = (
        'data: {"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=stream_response(without_usage)
    )

    async with LMStudioClient(settings) as client:
        result = await complete_vision(client, model_key="m", prompt="p", image_uris=["data:x"])

    assert result.text == "hello"
    assert result.usage_reported is False
    assert result.tokens_out == 0
    assert result.tokens_per_second == 0.0


@respx.mock
async def test_multi_chunk_content_is_concatenated_in_order(settings: Settings) -> None:
    body = (
        'data: {"choices":[{"delta":{"content":"The answer "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"is "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"42"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(return_value=stream_response(body))

    async with LMStudioClient(settings) as client:
        result = await complete_vision(client, model_key="m", prompt="p", image_uris=["data:x"])

    assert result.text == "The answer is 42"


@respx.mock
async def test_keepalives_and_malformed_chunks_are_skipped(settings: Settings) -> None:
    """A blank line or one bad frame must not abort a Run that is otherwise fine."""
    body = (
        "\n"
        ": keep-alive\n\n"
        "data: {not json}\n\n"
        'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(return_value=stream_response(body))

    async with LMStudioClient(settings) as client:
        result = await complete_vision(client, model_key="m", prompt="p", image_uris=["data:x"])

    assert result.text == "ok"


@respx.mock
async def test_an_empty_generation_reports_zero_ttft(settings: Settings) -> None:
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=stream_response('data: {"choices":[]}\n\ndata: [DONE]\n\n')
    )

    async with LMStudioClient(settings) as client:
        result = await complete_vision(client, model_key="m", prompt="p", image_uris=["data:x"])

    assert result.text == ""
    assert result.ttft_ms == 0.0


# --- reasoning models ---------------------------------------------------------

#: Captured from Gemma 4 26B A4B QAT answering `count-0000`. The Model streams its
#: working on `reasoning_content`, spends 509 of its 512 completion tokens there,
#: and is cut off by `max_tokens` before emitting a single character of `content`.
GEMMA_TRUNCATED_STREAM = (
    'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
    '"reasoning_content":"Okay, let\'s count the green triangles in this image."}}]}\n\n'
    'data: {"choices":[{"index":0,"delta":{"reasoning_content":" 1. Starting from the top"}}]}\n\n'
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n'
    'data: {"choices":[],"usage":{"prompt_tokens":157,"completion_tokens":512,'
    '"total_tokens":669,"completion_tokens_details":{"reasoning_tokens":509}}}\n\n'
    "data: [DONE]\n\n"
)


@respx.mock
async def test_reasoning_content_is_captured_not_discarded(settings: Settings) -> None:
    """A reasoning Model's output arrives on a field `content` never sees.

    Dropping it made a Model that thought for 509 tokens look like a Model that
    returned nothing at all, which is a completely different finding.
    """
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=stream_response(GEMMA_TRUNCATED_STREAM)
    )

    async with LMStudioClient(settings) as client:
        result = await complete_vision(client, model_key="g", prompt="p", image_uris=["data:x"])

    assert result.text == ""
    assert "count the green triangles" in result.reasoning_text
    assert result.reasoning_tokens == 509


@respx.mock
async def test_a_reply_cut_off_at_max_tokens_is_flagged_truncated(settings: Settings) -> None:
    """`finish_reason == "length"` means the Model never got to answer.

    Scoring that as a wrong answer turns the Comparison into a measurement of the
    token budget rather than of the Model.
    """
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=stream_response(GEMMA_TRUNCATED_STREAM)
    )

    async with LMStudioClient(settings) as client:
        result = await complete_vision(client, model_key="g", prompt="p", image_uris=["data:x"])

    assert result.finish_reason == "length"
    assert result.truncated is True


@respx.mock
async def test_a_completed_reply_is_not_flagged_truncated(settings: Settings) -> None:
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=stream_response(CAPTURED_STREAM)
    )

    async with LMStudioClient(settings) as client:
        result = await complete_vision(client, model_key="m", prompt="p", image_uris=["data:x"])

    assert result.truncated is False
    assert result.reasoning_tokens == 0


@respx.mock
async def test_a_reasoning_token_starts_the_clock_for_ttft(settings: Settings) -> None:
    """It is still the first token the Model produced."""
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=stream_response(GEMMA_TRUNCATED_STREAM)
    )

    async with LMStudioClient(settings) as client:
        result = await complete_vision(client, model_key="g", prompt="p", image_uris=["data:x"])

    assert result.ttft_ms > 0


# --- failures -----------------------------------------------------------------


@respx.mock
async def test_http_error_raises_an_api_error(settings: Settings) -> None:
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=httpx.Response(400, json={"error": "no such model"})
    )

    async with LMStudioClient(settings) as client:
        with pytest.raises(LMStudioApiError):
            await complete_vision(client, model_key="m", prompt="p", image_uris=["data:x"])


@respx.mock
async def test_a_dropped_connection_is_actionable(settings: Settings) -> None:
    respx.post(f"{BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(side_effect=httpx.ConnectError("refused"))

    async with LMStudioClient(settings) as client:
        with pytest.raises(LMStudioUnavailableError) as excinfo:
            await complete_vision(client, model_key="m", prompt="p", image_uris=["data:x"])

    assert "LM Studio" in (excinfo.value.remedy or "")
