"""Builders for OpenAI chat.completion objects and SSE chunks."""
import json
import time
import uuid

from .toolcalls import ParsedReply


def new_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


def map_usage(cli_usage: dict) -> dict:
    cache_read = int(cli_usage.get("cache_read_input_tokens") or 0)
    cache_create = int(cli_usage.get("cache_creation_input_tokens") or 0)
    prompt = int(cli_usage.get("input_tokens") or 0) + cache_read + cache_create
    completion = int(cli_usage.get("output_tokens") or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cache_read},
    }


def merge_cli_usage(a: dict, b: dict) -> dict:
    keys = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    return {k: int(a.get(k) or 0) + int(b.get(k) or 0) for k in keys}


def finish_reason(reply: ParsedReply, stop_reason: str | None) -> str:
    if reply.tool_calls:
        return "tool_calls"
    if stop_reason == "max_tokens":
        return "length"
    return "stop"


def completion(model: str, reply: ParsedReply, cli_usage: dict, stop_reason: str | None) -> dict:
    message: dict = {"role": "assistant", "content": reply.content}
    if reply.tool_calls:
        message["tool_calls"] = reply.tool_calls
    return {
        "id": new_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason(reply, stop_reason)}],
        "usage": map_usage(cli_usage),
    }


def chunk(cid: str, created: int, model: str, delta: dict | None = None,
          finish: str | None = None, usage: dict | None = None) -> dict:
    body = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [] if usage is not None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def sse(obj: dict | str) -> str:
    return f"data: {obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)}\n\n"
