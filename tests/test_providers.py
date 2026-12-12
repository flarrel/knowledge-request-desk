import json

import anthropic
import httpx
import openai
import pytest

from desk.agent import provider_model, search_runbooks

SIMULATED_URL = "https://provider.example"


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_provider_can_make_a_tool_call_against_a_simulated_api(provider):
    def respond(request):
        body = json.loads(request.content)
        assert body["model"] == "sample-model"
        assert "Search the runbooks" in str(body["messages"])
        if provider == "openai":
            assert request.url.path == "/v1/chat/completions"
            assert body["tools"][0]["function"]["name"] == "search_runbooks"
            payload = {
                "id": "simulated-response", "object": "chat.completion", "created": 1,
                "model": "sample-model", "choices": [{
                    "index": 0, "finish_reason": "tool_calls", "message": {
                        "role": "assistant", "content": None, "tool_calls": [{
                            "id": "simulated-call", "type": "function", "function": {
                                "name": "search_runbooks", "arguments": "{}",
                            },
                        }],
                    },
                }],
            }
        else:
            assert request.url.path == "/v1/messages"
            assert body["tools"][0]["name"] == "search_runbooks"
            payload = {
                "id": "simulated-response", "type": "message", "role": "assistant",
                "model": "sample-model", "stop_reason": "tool_use", "stop_sequence": None,
                "content": [{
                    "id": "simulated-call", "type": "tool_use", "name": "search_runbooks", "input": {},
                }],
                "usage": {"input_tokens": 12, "output_tokens": 5},
            }
        return httpx.Response(200, json=payload)

    url = f"{SIMULATED_URL}/v1" if provider == "openai" else SIMULATED_URL
    adapter = provider_model(provider, "sample-model", url, "simulated-key")
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        if provider == "openai":
            sdk = openai.OpenAI(base_url=url, api_key="simulated-key", http_client=transport)
            adapter.client = sdk.chat.completions
        else:
            sdk = anthropic.Anthropic(base_url=url, api_key="simulated-key", http_client=transport)
            adapter.__dict__["_client"] = sdk
        reply = adapter.bind_tools([search_runbooks], tool_choice="required").invoke("Search the runbooks")
    assert reply.tool_calls == [
        {"id": "simulated-call", "name": "search_runbooks", "args": {}, "type": "tool_call"}
    ]
