"""Opt-in: uses the real Claude subscription through a running gateway.

    uv run pytest tests/live -m live            (server must be running: start-server.bat)
Uses the official `openai` SDK, as a typical OpenAI-compatible client would.
"""
import json
import os

import pytest
from openai import OpenAI

pytestmark = pytest.mark.live

BASE = os.environ.get("GERSEM_URL", "http://127.0.0.1:8787/v1")
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


@pytest.fixture(scope="module")
def client():
    return OpenAI(base_url=BASE, api_key=os.environ.get("GERSEM_API_KEY") or "not-needed", timeout=180)


def test_plain_text(client):
    r = client.chat.completions.create(
        model="sonnet", max_tokens=100, temperature=0.2,
        messages=[{"role": "user", "content": "Reply with exactly the word PONG."}])
    assert "PONG" in r.choices[0].message.content
    assert r.usage.completion_tokens > 0


def test_streaming(client):
    stream = client.chat.completions.create(
        model="sonnet", stream=True, messages=[{"role": "user", "content": "Count 1 to 5, space separated."}])
    text = "".join((c.choices[0].delta.content or "") for c in stream if c.choices)
    assert "1" in text and "5" in text


def test_json_mode(client):
    r = client.chat.completions.create(
        model="sonnet", response_format={"type": "json_object"},
        messages=[{"role": "user", "content": 'Return {"ok": true} as JSON.'}])
    assert json.loads(r.choices[0].message.content)["ok"] is True


def test_tool_call_round_trip(client):
    messages = [{"role": "user", "content": "What is the weather in Jakarta? Use the tool."}]
    first = client.chat.completions.create(model="sonnet", messages=messages, tools=TOOLS)
    choice = first.choices[0]
    assert choice.finish_reason == "tool_calls"
    call = choice.message.tool_calls[0]
    assert call.function.name == "get_weather"
    assert json.loads(call.function.arguments)["city"].lower() == "jakarta"

    messages.append(choice.message.model_dump(exclude_none=True))
    messages.append({"role": "tool", "tool_call_id": call.id, "content": '{"temp_c": 31, "sky": "sunny"}'})
    final = client.chat.completions.create(model="sonnet", messages=messages, tools=TOOLS)
    assert final.choices[0].finish_reason == "stop"
    assert "31" in final.choices[0].message.content
