"""Parse real `claude -p --output-format stream-json` captures (tests/fixtures) without spawning anything."""
import asyncio
from pathlib import Path

import pytest

from gersem.config import Settings
from gersem.errors import GersemError
from gersem.runner import ClaudeRunner, Finished, TextDelta
from gersem.toolcalls import parse_reply

FIX = Path(__file__).parent / "fixtures"


class FakeProc:
    def __init__(self, data: bytes, returncode: int = 0):
        self.stdout = asyncio.StreamReader()
        self.stdout.feed_data(data)
        self.stdout.feed_eof()
        self.returncode = returncode

    async def wait(self):
        return self.returncode


async def events(name: str, returncode: int = 0):
    runner = ClaudeRunner(Settings())
    proc = FakeProc((FIX / name).read_bytes(), returncode)
    return [ev async for ev in runner._events(proc, [])]


async def test_plain_text_fixture_yields_deltas_then_result():
    evs = await events("plain_text.jsonl")
    deltas = [e.text for e in evs if isinstance(e, TextDelta)]
    final = evs[-1]
    assert isinstance(final, Finished)
    assert "".join(deltas) == final.result.text
    assert final.result.usage["output_tokens"] > 0
    assert final.result.stop_reason == "end_turn"


async def test_tool_call_fixture_parses_into_two_calls():
    evs = await events("tool_call.jsonl")
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    reply = parse_reply(evs[-1].result.text, tools)
    assert [c["function"]["name"] for c in reply.tool_calls] == ["get_weather", "get_weather"]


async def test_max_output_error_fixture_raises_gateway_error():
    with pytest.raises(GersemError) as ei:
        await events("max_tokens.jsonl", returncode=1)
    assert ei.value.status == 502
    assert "output token maximum" in ei.value.message
