import json

import pytest
from fastapi.testclient import TestClient

from gersem.config import Settings
from gersem.errors import GersemError
from gersem.main import create_app
from gersem.runner import Finished, RunResult, TextDelta

USAGE = {"input_tokens": 3, "output_tokens": 7, "cache_read_input_tokens": 10, "cache_creation_input_tokens": 5}
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


class FakeRunner:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def stream(self, system, user, model, partial=True):
        self.calls.append({"system": system, "user": user, "model": model, "partial": partial})
        r = self.replies.pop(0)
        if isinstance(r, GersemError):
            raise r
        if partial:
            for i in range(0, len(r), 4):
                yield TextDelta(r[i:i + 4])
        yield Finished(RunResult(text=r, usage=USAGE, stop_reason="end_turn"))


def client(replies, **settings):
    runner = FakeRunner(replies)
    app = create_app(Settings(model_map={"qwen2.5:14b": "opus"}, **settings), runner)
    return TestClient(app), runner


def sse_events(text: str):
    out = []
    for block in text.split("\n\n"):
        if block.startswith("data: "):
            payload = block[6:]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


def test_plain_completion_maps_usage_and_echoes_model():
    c, runner = client(["Hello there"])
    r = c.post("/v1/chat/completions", json={
        "model": "qwen2.5:14b", "max_tokens": 50, "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "qwen2.5:14b"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hello there"}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 18, "completion_tokens": 7, "total_tokens": 25,
                             "prompt_tokens_details": {"cached_tokens": 10}}
    assert runner.calls[0]["model"] == "opus"           # mapped
    assert runner.calls[0]["system"] == "Be brief."
    assert runner.calls[0]["user"] == "hi"


def test_unknown_model_uses_default_and_claude_alias_passes_through():
    c, runner = client(["a", "b"])
    c.post("/v1/chat/completions", json={"model": "gpt-4o", "messages": [{"role": "user", "content": "x"}]})
    c.post("/v1/chat/completions", json={"model": "haiku", "messages": [{"role": "user", "content": "x"}]})
    assert [call["model"] for call in runner.calls] == ["sonnet", "haiku"]


def test_streaming_emits_chunks_and_done():
    c, _ = client(["Hello world"])
    r = c.post("/v1/chat/completions", json={
        "model": "sonnet", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
    assert text == "Hello world"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert not any("usage" in ch for ch in chunks)


def test_streaming_include_usage_adds_final_usage_chunk():
    c, _ = client(["Hi"])
    r = c.post("/v1/chat/completions", json={
        "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "hi"}]})
    chunks = sse_events(r.text)[:-1]
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 7


def test_streaming_cli_error_before_first_byte_is_http_error():
    c, _ = client([GersemError(429, "usage limit reached", "rate_limit_error", code="rate_limit_exceeded")])
    r = c.post("/v1/chat/completions", json={"stream": True, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 429
    assert r.json()["error"]["type"] == "rate_limit_error"


def test_tool_calls_are_extracted_with_json_string_arguments():
    reply = ('<tool_call>{"name": "get_weather", "arguments": {"city": "Jakarta"}}</tool_call>'
             '<tool_call>{"name": "get_weather", "arguments": {"city": "Bandung"}}</tool_call>')
    c, runner = client([reply])
    r = c.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS})
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    calls = choice["message"]["tool_calls"]
    assert [json.loads(x["function"]["arguments"])["city"] for x in calls] == ["Jakarta", "Bandung"]
    assert all(x["id"].startswith("call_") and x["type"] == "function" for x in calls)
    assert "get_weather" in runner.calls[0]["system"]


def test_malformed_tool_call_triggers_one_repair_retry():
    good = '<tool_call>{"name": "get_weather", "arguments": {"city": "Jakarta"}}</tool_call>'
    c, runner = client(['<tool_call>{"name": "get_weather", "arguments": {city: Jakarta}}</tool_call>', good])
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "w"}], "tools": TOOLS})
    assert r.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert len(runner.calls) == 2
    assert "your_previous_invalid_reply" in runner.calls[1]["user"]
    assert r.json()["usage"]["completion_tokens"] == 14      # usage of both attempts is summed


def test_tool_history_is_rendered_as_transcript():
    c, runner = client(["It is sunny in Jakarta."])
    r = c.post("/v1/chat/completions", json={"tools": TOOLS, "messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Jakarta"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}]})
    assert r.json()["choices"][0]["message"]["content"] == "It is sunny in Jakarta."
    user = runner.calls[0]["user"]
    assert user.startswith("<conversation_history>")
    assert '<tool_call id="call_1">' in user and '<turn role="tool" tool_call_id="call_1">sunny</turn>' in user


def test_json_mode_strips_fences_and_prose():
    c, runner = client(['Sure!\n```json\n{"a": 1}\n```'])
    r = c.post("/v1/chat/completions", json={
        "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "x"}]})
    assert json.loads(r.json()["choices"][0]["message"]["content"]) == {"a": 1}
    assert "valid JSON object" in runner.calls[0]["system"]


def test_json_mode_repairs_once_then_gives_up_gracefully():
    c, runner = client(["not json", "still not json"])
    r = c.post("/v1/chat/completions", json={
        "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "still not json"
    assert len(runner.calls) == 2


def test_streaming_with_tools_is_buffered_and_chunked():
    reply = '<tool_call>{"name": "get_weather", "arguments": {"city": "Jakarta"}}</tool_call>'
    c, _ = client([reply])
    r = c.post("/v1/chat/completions", json={
        "stream": True, "tools": TOOLS, "messages": [{"role": "user", "content": "w"}]})
    chunks = sse_events(r.text)[:-1]
    tc = [ch["choices"][0]["delta"]["tool_calls"][0] for ch in chunks if "tool_calls" in ch["choices"][0]["delta"]]
    assert tc[0]["index"] == 0 and tc[0]["function"]["name"] == "get_weather"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("payload", [
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
    {"messages": []},
    {"messages": [{"role": "system", "content": "only system"}]},
    {"messages": [{"role": "weird", "content": "x"}]},
    {"nomessages": True},
])
def test_bad_input_is_400_in_openai_envelope(payload):
    c, _ = client(["unused"])
    r = c.post("/v1/chat/completions", json=payload)
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_api_key_enforced_when_configured():
    c, _ = client(["ok"], api_key="secret")
    body = {"messages": [{"role": "user", "content": "x"}]}
    assert c.post("/v1/chat/completions", json=body).status_code == 401
    ok = c.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer secret"})
    assert ok.status_code == 200


def test_models_lists_aliases_and_mapped_names():
    c, _ = client([])
    ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
    assert {"sonnet", "opus", "qwen2.5:14b"} <= set(ids)
