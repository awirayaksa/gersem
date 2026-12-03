"""OpenAI chat request -> (system prompt, user prompt) for the Claude CLI."""
import json
from dataclasses import dataclass

from .errors import bad_request
from .toolcalls import render_call, render_tools_section

DEFAULT_SYSTEM = "You are a helpful assistant."

TRANSCRIPT_RULES = (
    'The user message contains the conversation so far inside <conversation_history>, as <turn role="..."> '
    "entries (user, assistant, tool). Reply with ONLY the next assistant message: plain text, or tool calls if "
    "tools are available. Do not wrap your reply in a <turn> tag and do not repeat earlier turns."
)

JSON_RULES = (
    "Respond with a single valid JSON object and nothing else: no prose before or after, no markdown code fences."
)


@dataclass
class Prompts:
    system: str
    user: str
    tools: list[dict]
    json_mode: bool


def _text(content, role: str) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text", "")))
            else:
                kind = p.get("type") if isinstance(p, dict) else type(p).__name__
                raise bad_request(
                    f"Unsupported content part '{kind}' in {role} message; only text is supported",
                    param="messages")
        return "".join(parts)
    raise bad_request(f"Invalid content in {role} message", param="messages")


def build_prompts(messages: list[dict], tools: list[dict] | None, tool_choice=None,
                  response_format: dict | None = None) -> Prompts:
    if not messages:
        raise bad_request("'messages' must be a non-empty list", param="messages")
    tools = [] if tool_choice == "none" else (tools or [])
    for t in tools:
        if t.get("type") != "function" or not t.get("function", {}).get("name"):
            raise bad_request("Only function tools are supported", param="tools")

    system_parts: list[str] = []
    turns: list[tuple[str, str, dict]] = []
    for m in messages:
        role = m.get("role")
        if role in ("system", "developer"):
            system_parts.append(_text(m.get("content"), role))
        elif role in ("user", "assistant", "tool"):
            turns.append((role, _text(m.get("content"), role), m))
        else:
            raise bad_request(f"Unsupported message role '{role}'", param="messages")
    if not turns:
        raise bad_request("At least one user message is required", param="messages")

    simple = len(turns) == 1 and turns[0][0] == "user"
    if simple:
        user = turns[0][1]
    else:
        rendered = []
        for role, text, m in turns:
            if role == "assistant":
                calls = "".join(render_call(c) for c in (m.get("tool_calls") or []))
                rendered.append(f'<turn role="assistant">{text}{calls}</turn>')
            elif role == "tool":
                rendered.append(f'<turn role="tool" tool_call_id="{m.get("tool_call_id", "")}">{text}</turn>')
            else:
                rendered.append(f'<turn role="user">{text}</turn>')
        user = "<conversation_history>\n" + "\n".join(rendered) + "\n</conversation_history>"

    system = "\n\n".join(p for p in system_parts if p.strip()) or DEFAULT_SYSTEM
    if not simple:
        system += "\n\n" + TRANSCRIPT_RULES
    if tools:
        system += "\n\n" + render_tools_section(tools, tool_choice)
    json_mode = bool(response_format and response_format.get("type") in ("json_object", "json_schema"))
    if json_mode:
        system += "\n\n" + JSON_RULES
        schema = (response_format.get("json_schema") or {}).get("schema")
        if schema:
            system += " It must conform to this JSON Schema: " + json.dumps(schema, ensure_ascii=False)
    return Prompts(system=system, user=user, tools=tools, json_mode=json_mode)


def repair_prompt(user: str, previous: str, error: str) -> str:
    return (f"{user}\n\n<your_previous_invalid_reply>\n{previous}\n</your_previous_invalid_reply>\n"
            f"<problem>{error}</problem>\n"
            "Your previous reply was invalid. Reply again with a corrected, valid reply only.")
