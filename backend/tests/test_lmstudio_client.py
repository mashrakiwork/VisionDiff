"""Contract tests for the LM Studio client.

The fixtures below are verbatim captures from a live LM Studio instance, not
hand-written guesses. That is the point: if a future LM Studio release changes the
shape of ``capabilities``, these tests fail loudly instead of the catalog quietly
deciding that nothing supports vision.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from app.core.config import Settings
from app.core.errors import LMStudioUnavailableError
from app.core.glossary import ApiSurface
from app.lmstudio.client import LMStudioClient, probe_server

BASE_URL = "http://127.0.0.1:1234"

# --- captured payloads -------------------------------------------------------

V1_PAYLOAD = {
    "models": [
        {
            "type": "llm",
            "publisher": "google",
            "key": "google/gemma-4-26b-a4b-qat",
            "display_name": "Gemma 4 26B A4B QAT",
            "architecture": "gemma4",
            "quantization": {"name": "Q4_0", "bits_per_weight": 4},
            "size_bytes": 15634263816,
            "params_string": "26B-A4B",
            "loaded_instances": [
                {
                    "id": "google/gemma-4-26b-a4b-qat",
                    "config": {"context_length": 65536, "flash_attention": True},
                    "remaining_ttl_seconds": 1413,
                }
            ],
            "max_context_length": 262144,
            "format": "gguf",
            "capabilities": {
                "vision": True,
                "trained_for_tool_use": True,
                "reasoning": {"allowed_options": ["off", "on"], "default": "on"},
            },
            "variants": ["google/gemma-4-26b-a4b-qat@q4_0"],
            "selected_variant": "google/gemma-4-26b-a4b-qat@q4_0",
        },
        {
            "type": "llm",
            "publisher": "unsloth",
            "key": "unsloth/deepseek-v4-flash-0731",
            "display_name": "DeepSeek v4 Flash 0731 UD",
            "architecture": "deepseek4",
            "quantization": {"name": "IQ1_S", "bits_per_weight": 1},
            "size_bytes": 82539237792,
            "params_string": "256x8.4B",
            "loaded_instances": [],
            "max_context_length": 1048576,
            "format": "gguf",
            "capabilities": {"vision": False, "trained_for_tool_use": False},
        },
    ]
}

V0_PAYLOAD = {
    "object": "list",
    "data": [
        {
            "id": "google/gemma-4-26b-a4b-qat",
            "object": "model",
            "type": "vlm",
            "publisher": "google",
            "arch": "gemma4",
            "compatibility_type": "gguf",
            "quantization": "Q4_0",
            "state": "loaded",
            "max_context_length": 262144,
            "capabilities": ["tool_use"],
        },
        {
            "id": "text-embedding-nomic-embed-text-v1.5",
            "object": "model",
            "type": "embeddings",
            "publisher": "nomic-ai",
            "arch": "nomic-bert",
            "compatibility_type": "gguf",
            "state": "not-loaded",
            "max_context_length": 2048,
        },
    ],
}


@pytest.fixture
def settings() -> Settings:
    return Settings(lmstudio_base_url=BASE_URL, lmstudio_api_token="")


# --- v1 ----------------------------------------------------------------------


@respx.mock
async def test_v1_parses_vision_capability(settings: Settings) -> None:
    respx.get(f"{BASE_URL}/api/v1/models").mock(return_value=httpx.Response(200, json=V1_PAYLOAD))

    async with LMStudioClient(settings) as client:
        models = await client.list_models()

    gemma, deepseek = models
    assert gemma.is_vision is True
    assert deepseek.is_vision is False
    assert gemma.source is ApiSurface.REST_V1


@respx.mock
async def test_v1_reads_the_reasoning_capability(settings: Settings) -> None:
    """A nested object, and absent entirely on Models with no reasoning mode.

    Both shapes appear in this payload — Gemma carries
    ``{"allowed_options": ["off", "on"], "default": "on"}`` and DeepSeek has no
    ``reasoning`` key at all — because the missing case is the one that would
    throw, and it is the common one.

    Recorded rather than enforced: LM Studio accepts ``reasoning_effort`` for any
    Model and a Model without a reasoning mode ignores it, verified against
    Qwen3-VL-2B. This exists so a Report can state what the setting meant.
    """
    respx.get(f"{BASE_URL}/api/v1/models").mock(return_value=httpx.Response(200, json=V1_PAYLOAD))

    async with LMStudioClient(settings) as client:
        gemma, deepseek = await client.list_models()

    assert gemma.reasoning_options == ["off", "on"]
    assert gemma.reasoning_default == "on"
    assert deepseek.reasoning_options == []
    assert deepseek.reasoning_default == ""


@respx.mock
async def test_v1_extracts_variant_and_loaded_state(settings: Settings) -> None:
    respx.get(f"{BASE_URL}/api/v1/models").mock(return_value=httpx.Response(200, json=V1_PAYLOAD))

    async with LMStudioClient(settings) as client:
        gemma = (await client.list_models())[0]

    assert gemma.variant == "q4_0"
    assert gemma.qualified_key == "google/gemma-4-26b-a4b-qat@q4_0"
    assert gemma.is_loaded is True
    assert gemma.loaded_context_length == 65536
    assert gemma.quantization == "Q4_0"
    assert gemma.bits_per_weight == 4


@respx.mock
async def test_list_vision_models_excludes_text_only(settings: Settings) -> None:
    """The Comparison gate. A text-only Model must never reach the runner."""
    respx.get(f"{BASE_URL}/api/v1/models").mock(return_value=httpx.Response(200, json=V1_PAYLOAD))

    async with LMStudioClient(settings) as client:
        vision = await client.list_vision_models()

    assert [m.key for m in vision] == ["google/gemma-4-26b-a4b-qat"]


# --- fallback ladder ---------------------------------------------------------


@respx.mock
async def test_falls_back_to_v0_when_v1_errors(settings: Settings) -> None:
    respx.get(f"{BASE_URL}/api/v1/models").mock(return_value=httpx.Response(500, text="boom"))
    respx.get(f"{BASE_URL}/api/v0/models").mock(return_value=httpx.Response(200, json=V0_PAYLOAD))

    async with LMStudioClient(settings) as client:
        models = await client.list_models()

    assert [m.source for m in models] == [ApiSurface.REST_V0, ApiSurface.REST_V0]
    # v0 signals vision only through `type`, never through `capabilities`.
    assert models[0].is_vision is True
    assert models[1].is_vision is False


@respx.mock
async def test_falls_back_to_cli_when_server_is_down(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression guard for the whole point of the ladder.

    A stopped LM Studio server raises ConnectError, which surfaces as
    LMStudioUnavailableError — not LMStudioApiError. Failing to catch it meant the
    CLI fallback never ran in the one situation it exists for.
    """
    respx.get(f"{BASE_URL}/api/v1/models").mock(side_effect=httpx.ConnectError("refused"))
    respx.get(f"{BASE_URL}/api/v0/models").mock(side_effect=httpx.ConnectError("refused"))

    called = False

    async def fake_cli(_settings: Settings) -> list[object]:
        nonlocal called
        called = True
        return []

    monkeypatch.setattr("app.lmstudio.cli.list_models_via_cli", fake_cli)

    async with LMStudioClient(settings) as client:
        await client.list_models()

    assert called, "CLI fallback was not reached when the server was unreachable"


@respx.mock
async def test_connection_refused_raises_actionable_error(settings: Settings) -> None:
    respx.get(f"{BASE_URL}/api/v1/models").mock(
        side_effect=httpx.ConnectError("connection refused")
    )
    respx.get(f"{BASE_URL}/api/v0/models").mock(
        side_effect=httpx.ConnectError("connection refused")
    )

    async with LMStudioClient(settings) as client:
        with pytest.raises(LMStudioUnavailableError) as excinfo:
            await client._list_models_v1()

    assert "lms server start" in (excinfo.value.remedy or "")


# --- lifecycle ---------------------------------------------------------------


#: A Model loaded three times over. LM Studio permits this and names the copies
#: ``key``, ``key:2``, ``key:3`` — captured from a live server after three Runs
#: against the same Model left 13 GB of a 16 GB card occupied.
MULTI_INSTANCE_PAYLOAD = {
    "models": [
        {
            "key": "qwen/qwen3-vl-2b",
            "type": "vlm",
            "publisher": "qwen",
            "display_name": "Qwen3 VL 2B",
            "size_bytes": 1_924_000_000,
            "capabilities": {"vision": True, "trained_for_tool_use": False},
            "loaded_instances": [
                {"id": "qwen/qwen3-vl-2b", "config": {"context_length": 8192}},
                {"id": "qwen/qwen3-vl-2b:2", "config": {"context_length": 8192}},
                {"id": "qwen/qwen3-vl-2b:3", "config": {"context_length": 8192}},
            ],
        }
    ]
}


@respx.mock
async def test_unload_frees_every_instance_by_instance_id(settings: Settings) -> None:
    """The bug this pins: unloading is per instance, not per Model.

    ``POST /api/v1/models/unload`` rejects a request naming only the Model with
    ``missing_required_parameter``. Sending ``{"model": key}`` and treating the
    resulting 400 as "already unloaded" makes the call look successful while the
    weights stay resident, which is exactly what happened on a live server.
    """
    respx.get(f"{BASE_URL}/api/v1/models").mock(
        return_value=httpx.Response(200, json=MULTI_INSTANCE_PAYLOAD)
    )
    unload = respx.post(f"{BASE_URL}/api/v1/models/unload").mock(
        return_value=httpx.Response(200, json={})
    )

    async with LMStudioClient(settings) as client:
        freed = await client.unload_model("qwen/qwen3-vl-2b")

    assert freed == 3
    bodies = [json.loads(call.request.read()) for call in unload.calls]
    assert bodies == [
        {"instance_id": "qwen/qwen3-vl-2b"},
        {"instance_id": "qwen/qwen3-vl-2b:2"},
        {"instance_id": "qwen/qwen3-vl-2b:3"},
    ]
    # The shape the real server refuses must never be sent again.
    assert all("model" not in body for body in bodies)


@respx.mock
async def test_unload_of_absent_model_issues_no_request(settings: Settings) -> None:
    """Nothing resident means nothing to unload, and no call to make."""
    respx.get(f"{BASE_URL}/api/v1/models").mock(return_value=httpx.Response(200, json=V1_PAYLOAD))
    unload = respx.post(f"{BASE_URL}/api/v1/models/unload").mock(
        return_value=httpx.Response(200, json={})
    )

    async with LMStudioClient(settings) as client:
        assert await client.unload_model("some/model") == 0

    assert unload.call_count == 0


@respx.mock
async def test_a_failing_unload_is_reported_not_swallowed(settings: Settings) -> None:
    """A refused unload must not be counted as freed.

    Reporting zero is what lets the caller — and the runner's stranded-model
    cleanup — know VRAM is still held.
    """
    respx.get(f"{BASE_URL}/api/v1/models").mock(
        return_value=httpx.Response(200, json=MULTI_INSTANCE_PAYLOAD)
    )
    respx.post(f"{BASE_URL}/api/v1/models/unload").mock(
        return_value=httpx.Response(400, json={"error": {"message": "nope"}})
    )

    async with LMStudioClient(settings) as client:
        assert await client.unload_model("qwen/qwen3-vl-2b") == 0


@respx.mock
async def test_unload_all_only_touches_loaded_models(settings: Settings) -> None:
    respx.get(f"{BASE_URL}/api/v1/models").mock(return_value=httpx.Response(200, json=V1_PAYLOAD))
    unload = respx.post(f"{BASE_URL}/api/v1/models/unload").mock(
        return_value=httpx.Response(200, json={})
    )

    async with LMStudioClient(settings) as client:
        assert await client.unload_all() == 1

    assert unload.call_count == 1
    assert json.loads(unload.calls[0].request.read()) == {
        "instance_id": "google/gemma-4-26b-a4b-qat"
    }


@respx.mock
async def test_load_sends_context_length(settings: Settings) -> None:
    load = respx.post(f"{BASE_URL}/api/v1/models/load").mock(
        return_value=httpx.Response(200, json={})
    )

    async with LMStudioClient(settings) as client:
        await client.load_model("google/gemma-4-26b-a4b-qat", context_length=8192)

    assert b'"context_length":8192' in load.calls[0].request.read()


@respx.mock
async def test_api_token_is_sent_when_configured() -> None:
    settings = Settings(lmstudio_base_url=BASE_URL, lmstudio_api_token="secret-token")
    route = respx.get(f"{BASE_URL}/api/v1/models").mock(
        return_value=httpx.Response(200, json=V1_PAYLOAD)
    )

    async with LMStudioClient(settings) as client:
        await client.list_models()

    assert route.calls[0].request.headers["authorization"] == "Bearer secret-token"


# --- probe -------------------------------------------------------------------


@respx.mock
async def test_probe_reports_model_count(settings: Settings) -> None:
    respx.get(f"{BASE_URL}/api/v1/models").mock(return_value=httpx.Response(200, json=V1_PAYLOAD))

    ok, detail = await probe_server(settings)

    assert ok is True
    assert "2 model(s)" in detail


@respx.mock
async def test_probe_never_raises_when_server_is_down(settings: Settings) -> None:
    respx.get(f"{BASE_URL}/api/v1/models").mock(side_effect=httpx.ConnectError("refused"))

    ok, detail = await probe_server(settings)

    assert ok is False
    assert "unreachable" in detail
