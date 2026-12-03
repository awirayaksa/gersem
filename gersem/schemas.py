from typing import Any

from pydantic import BaseModel, ConfigDict


class ChatRequest(BaseModel):
    """Permissive: unknown top-level fields (e.g. chat_template_kwargs) are accepted and ignored."""
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[dict[str, Any]]
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    response_format: dict[str, Any] | None = None
