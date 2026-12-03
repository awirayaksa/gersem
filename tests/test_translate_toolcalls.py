import pytest

from gersem.errors import GersemError
from gersem.toolcalls import ToolCallError, parse_reply, render_call
from gersem.translate import DEFAULT_SYSTEM, build_prompts

TOOLS = [{"type": "function", "function": {"name": "search", "description": "d", "parameters": {"type": "object"}}}]


def test_single_user_message_is_sent_verbatim_with_default_system():
    p = build_prompts([{"role": "user", "content": "hello"}], None)
    assert p.user == "hello" and p.system == DEFAULT_SYSTEM


def test_multiple_system_messages_are_joined_and_developer_role_is_accepted():
    p = build_prompts([{"role": "system", "content": "A"}, {"role": "developer", "content": "B"},
                       {"role": "user", "content": "x"}], None)
    assert p.system == "A\n\nB"


def test_multi_turn_uses_transcript_and_rules():
    p = build_prompts([{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                       {"role": "user", "content": "q2"}], None)
    assert '<turn role="assistant">a1</turn>' in p.user
    assert "ONLY the next assistant message" in p.system


def test_tool_choice_none_drops_tools_and_required_is_stated():
    assert build_prompts([{"role": "user", "content": "x"}], TOOLS, "none").tools == []
    assert "MUST call at least one" in build_prompts([{"role": "user", "content": "x"}], TOOLS, "required").system


def test_array_text_parts_are_concatenated():
    p = build_prompts([{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}], None)
    assert p.user == "ab"


def test_non_function_tool_rejected():
    with pytest.raises(GersemError):
        build_prompts([{"role": "user", "content": "x"}], [{"type": "retrieval"}])


def test_parse_reply_plain_text_has_no_calls():
    r = parse_reply("just text", TOOLS)
    assert r.content == "just text" and r.tool_calls == []


def test_parse_reply_keeps_text_before_calls_and_drops_trailing_fence():
    r = parse_reply('Let me look.\n```\n<tool_call>{"name":"search","arguments":{"q":"x"}}</tool_call>', TOOLS)
    assert r.content == "Let me look."
    assert r.tool_calls[0]["function"]["arguments"] == '{"q": "x"}'


def test_parse_reply_defaults_missing_arguments_to_empty_object():
    r = parse_reply('<tool_call>{"name":"search"}</tool_call>', TOOLS)
    assert r.tool_calls[0]["function"]["arguments"] == "{}"


@pytest.mark.parametrize("bad", [
    '<tool_call>{"name":"nope","arguments":{}}</tool_call>',
    '<tool_call>not json</tool_call>',
    '<tool_call>{"name":"search","arguments":[1]}</tool_call>',
])
def test_parse_reply_rejects_bad_blocks(bad):
    with pytest.raises(ToolCallError):
        parse_reply(bad, TOOLS)


def test_history_rendering_round_trips_through_parser():
    rendered = render_call({"id": "call_9", "function": {"name": "search", "arguments": '{"q":"x"}'}})
    r = parse_reply(rendered, TOOLS)
    assert r.tool_calls[0]["function"]["name"] == "search"
