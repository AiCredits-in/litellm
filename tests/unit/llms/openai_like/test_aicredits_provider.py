import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm

_BASE_URL: Final = "https://api.aicredits.in/v1"
_CHAT_URL: Final = f"{_BASE_URL}/chat/completions"
_SLASH_MODEL: Final = "anthropic/claude-sonnet-5.5"

_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_aicredits",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _SLASH_MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from AICredits"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}

_TOOL_CALL_COMPLETION: Final = {
    "id": "chatcmpl_aicredits_tool",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _SLASH_MODEL,
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Pune"}'},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14},
}

_STREAM_BODY: Final = (
    "".join(
        "data: " + json.dumps(chunk) + "\n\n"
        for chunk in (
            {
                "id": "chatcmpl_aicredits_stream",
                "object": "chat.completion.chunk",
                "created": 1_790_000_000,
                "model": _SLASH_MODEL,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}, "finish_reason": None}],
            },
            {
                "id": "chatcmpl_aicredits_stream",
                "object": "chat.completion.chunk",
                "created": 1_790_000_000,
                "model": _SLASH_MODEL,
                "choices": [{"index": 0, "delta": {"content": "stream"}, "finish_reason": "stop"}],
            },
        )
    )
    + "data: [DONE]\n\n"
)

_MESSAGES: Final = [{"role": "user", "content": "Say hello"}]


def test_aicredits_is_registered_as_an_openai_compatible_provider():
    from litellm.constants import openai_compatible_endpoints, openai_compatible_providers
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry
    from litellm.types.utils import LlmProviders

    assert LlmProviders.AICREDITS.value == "aicredits"
    assert "aicredits" in litellm.provider_list
    assert "aicredits" in openai_compatible_providers
    assert _BASE_URL in openai_compatible_endpoints
    assert JSONProviderRegistry.exists("aicredits")


def test_aicredits_json_config_reads_its_own_env_vars():
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    config: Final = JSONProviderRegistry.get("aicredits")

    assert config is not None
    assert config.base_url == _BASE_URL
    assert config.api_key_env == "AICREDITS_API_KEY"
    assert config.api_base_env == "AICREDITS_API_BASE"


def test_aicredits_provider_resolution_keeps_the_slash_in_the_model_name(monkeypatch: pytest.MonkeyPatch):
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    monkeypatch.setenv("AICREDITS_API_KEY", "aicredits-env-key")
    monkeypatch.delenv("AICREDITS_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=f"aicredits/{_SLASH_MODEL}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == _SLASH_MODEL
    assert provider == "aicredits"
    assert api_key == "aicredits-env-key"
    assert api_base == _BASE_URL


def test_aicredits_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    monkeypatch.setenv("AICREDITS_API_KEY", "aicredits-env-key")
    monkeypatch.setenv("AICREDITS_API_BASE", "https://aicredits.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=f"aicredits/{_SLASH_MODEL}",
        custom_llm_provider=None,
        api_base="https://aicredits.internal.example/v1",
        api_key="aicredits-explicit-key",
    )

    assert provider == "aicredits"
    assert api_key == "aicredits-explicit-key"
    assert api_base == "https://aicredits.internal.example/v1"


def test_aicredits_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    monkeypatch.setenv("AICREDITS_API_KEY", "aicredits-env-key")
    monkeypatch.setenv("AICREDITS_API_BASE", "https://aicredits.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model=f"aicredits/{_SLASH_MODEL}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "aicredits"
    assert api_base == "https://aicredits.env.example/v1"


def test_aicredits_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    monkeypatch.setenv("AICREDITS_API_KEY", "aicredits-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="claude-sonnet-5.5",
        custom_llm_provider=None,
        api_base=_BASE_URL,
        api_key=None,
    )

    assert model == "claude-sonnet-5.5"
    assert provider == "aicredits"
    assert api_key == "aicredits-env-key"
    assert api_base == _BASE_URL


def test_aicredits_chat_completion_sends_the_slash_model_name_upstream(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AICREDITS_API_BASE", raising=False)
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=f"aicredits/{_SLASH_MODEL}",
            messages=_MESSAGES,
            api_key="aicredits-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer aicredits-test-key"
    assert body["model"] == _SLASH_MODEL
    assert body["messages"] == _MESSAGES
    assert response.choices[0].message.content == "Hello from AICredits"
    assert response.usage.total_tokens == 7


def test_aicredits_chat_completion_reads_the_key_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AICREDITS_API_KEY", "aicredits-env-key")
    monkeypatch.delenv("AICREDITS_API_BASE", raising=False)
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(200, json=_CHAT_COMPLETION)
        litellm.completion(model=f"aicredits/{_SLASH_MODEL}", messages=_MESSAGES)

    assert route.calls.last.request.headers["authorization"] == "Bearer aicredits-env-key"


def test_aicredits_chat_completion_passes_tools_through():
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }
    ]
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(200, json=_TOOL_CALL_COMPLETION)
        response: Final = litellm.completion(
            model=f"aicredits/{_SLASH_MODEL}",
            messages=[{"role": "user", "content": "Weather in Pune?"}],
            tools=tools,
            api_key="aicredits-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["tools"] == tools
    assert body["model"] == _SLASH_MODEL
    tool_call: Final = response.choices[0].message.tool_calls[0]
    assert tool_call.function.name == "get_weather"
    assert json.loads(tool_call.function.arguments) == {"city": "Pune"}


def test_aicredits_chat_completion_streams_chunks():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            200, headers={"content-type": "text/event-stream"}, content=_STREAM_BODY
        )
        stream: Final = litellm.completion(
            model=f"aicredits/{_SLASH_MODEL}",
            messages=_MESSAGES,
            stream=True,
            api_key="aicredits-test-key",
        )
        text: Final = "".join(chunk.choices[0].delta.content or "" for chunk in stream)

    body: Final = json.loads(route.calls.last.request.content)
    assert body["stream"] is True
    assert body["model"] == _SLASH_MODEL
    assert text == "Hello stream"


def test_aicredits_dashboard_form_lists_the_provider_once():
    path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    entries: Final = [entry for entry in json.loads(path.read_text()) if entry["litellm_provider"] == "aicredits"]

    assert len(entries) == 1
    fields: Final = {field["key"]: field for field in entries[0]["credential_fields"]}
    assert fields["api_key"]["required"] is True
    assert fields["api_key"]["field_type"] == "password"
    assert fields["api_base"]["required"] is False
    assert entries[0]["default_model_placeholder"].startswith("aicredits/")


def test_aicredits_endpoint_matrix_matches_between_root_and_backup():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup_entry: Final = json.loads(backup_path.read_text())["providers"]["aicredits"]
    root_entry: Final = json.loads(root_path.read_text())["providers"]["aicredits"]

    assert backup_entry == root_entry
    assert root_entry["url"] == "https://docs.litellm.ai/docs/providers/aicredits"
