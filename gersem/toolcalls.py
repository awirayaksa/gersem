"""Prompt-level emulation of OpenAI tool calling via <tool_call>{json}</tool_call> blocks."""
import json
import re
import uuid
from dataclasses import dataclass, field

TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
OPEN_ID_RE = re.compile(r'<tool_call\s+id="[^"]*">')
FENCE_TAIL_RE = re.compile(r"(?:\s*```[a-zA-Z]*)+\s*$")
FENCE_BODY_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


class ToolCallError(ValueError):
    pass


@dataclass
class ParsedReply:
    content: str | None
    tool_calls: list[dict] = field(default_factory=list)


def tool_names(tools: list[dict]) -> set[str]:
    return {t["function"]["name"] for t in tools if isinstance(t, dict) and "function" in t}


def render_tools_section(tools: list[dict], tool_choice=None) -> str:
    lines = [
        "# Tools",
        "",
        "You can call the functions listed below. To call one or more functions, output one "
        '<tool_call>{"name": "<function name>", "arguments": {<JSON object matching the schema>}}</tool_call> '
        "block per call and nothing after the last block. Several independent calls may be made in one reply. "
        'Never invent or guess a tool result: results arrive later as <turn role="tool"> entries. '
        "If no function is needed, answer normally in plain text without any <tool_call> block.",
        "",
    ]
    for t in tools:
        fn = t.get("function", {})
        schema = json.dumps(fn.get("parameters") or {"type": "object", "properties": {}}, ensure_ascii=False)
        lines.append(f"- {fn.get('name')}: {(fn.get('description') or '').strip()}")
        lines.append(f"  Parameters (JSON Schema): {schema}")
    if tool_choice == "required":
        lines += ["", "You MUST call at least one function in this reply."]
    elif isinstance(tool_choice, dict) and tool_choice.get("function", {}).get("name"):
        lines += ["", f"You MUST call the function \"{tool_choice['function']['name']}\" in this reply."]
    return "\n".join(lines)


def render_call(call: dict) -> str:
    fn = call.get("function", {})
    raw = fn.get("arguments", "{}")
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        args = raw
    payload = json.dumps({"name": fn.get("name"), "arguments": args}, ensure_ascii=False)
    return f'<tool_call id="{call.get("id", "")}">{payload}</tool_call>'


def parse_reply(text: str, tools: list[dict]) -> ParsedReply:
    """Extract tool calls from model text. Raises ToolCallError when a block is malformed."""
    normalized = OPEN_ID_RE.sub("<tool_call>", text)
    matches = list(TOOL_RE.finditer(normalized))
    if not matches:
        return ParsedReply(content=text)
    names = tool_names(tools)
    calls: list[dict] = []
    for m in matches:
        body = FENCE_BODY_RE.sub("", m.group(1).strip()).strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError as e:
            raise ToolCallError(f"tool_call block is not valid JSON ({e.msg}): {body[:200]}") from None
        if not isinstance(obj, dict) or obj.get("name") not in names:
            raise ToolCallError(f"unknown or missing function name; available: {sorted(names)}")
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                raise ToolCallError("arguments must be a JSON object") from None
        if not isinstance(args, dict):
            raise ToolCallError("arguments must be a JSON object")
        calls.append({
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {"name": obj["name"], "arguments": json.dumps(args, ensure_ascii=False)},
        })
    before = FENCE_TAIL_RE.sub("", normalized[:matches[0].start()]).strip()
    return ParsedReply(content=before or None, tool_calls=calls)
