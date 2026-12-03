from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GERSEM_", env_file=".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8787
    api_key: str = ""
    default_model: str = "sonnet"
    model_map: dict[str, str] = {}
    max_concurrency: int = 4
    timeout_seconds: float = 600.0
    claude_bin: str = "claude"
    thinking_tokens: int = 0


@lru_cache
def get_settings() -> Settings:
    return Settings()


CLAUDE_ALIASES = ("sonnet", "opus", "haiku", "fable")


def resolve_model(requested: str | None, settings: Settings) -> str:
    """Claude aliases/ids pass through; other names go through the map, then the default."""
    if requested:
        if requested in CLAUDE_ALIASES or requested.startswith("claude-"):
            return requested
        if requested in settings.model_map:
            return settings.model_map[requested]
    return settings.default_model
