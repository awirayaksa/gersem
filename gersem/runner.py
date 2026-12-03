"""Spawns the local `claude` CLI (headless) and turns its stream-json output into events."""
import asyncio
import json
import os
import shutil
import tempfile
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .errors import GersemError

STRIPPED_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")


@dataclass
class TextDelta:
    text: str


@dataclass
class RunResult:
    text: str = ""
    usage: dict = field(default_factory=dict)
    stop_reason: str | None = None


@dataclass
class Finished:
    result: RunResult


Event = TextDelta | Finished


def _unlink_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _error_from_result(d: dict, stderr: str) -> GersemError:
    text = str(d.get("result") or stderr or "Claude Code reported an error").strip()
    low = text.lower()
    if d.get("api_error_status") == 429 or "rate limit" in low or "usage limit" in low or "limit reached" in low:
        return GersemError(429, text, "rate_limit_error", code="rate_limit_exceeded")
    if d.get("api_error_status") in (401, 403) or "not logged in" in low or "/login" in low:
        return GersemError(502, f"Claude Code is not authenticated: {text}", "api_error", code="claude_auth")
    return GersemError(502, text, "api_error", code="claude_error")


class ClaudeRunner:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._sem = asyncio.Semaphore(settings.max_concurrency)
        self._workdir = Path(tempfile.gettempdir()) / "gersem-work"
        self._workdir.mkdir(parents=True, exist_ok=True)
        self._sweep_stale()

    def _sweep_stale(self, max_age_seconds: float = 3600) -> None:
        """Remove prompt files left behind by an earlier crash."""
        cutoff = time.time() - max_age_seconds
        for f in self._workdir.glob("tmp*.txt"):
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
            except OSError:
                pass

    def _binary(self) -> str:
        path = shutil.which(self.settings.claude_bin)
        if not path:
            raise GersemError(502, f"Claude CLI '{self.settings.claude_bin}' not found on PATH",
                              "api_error", code="claude_missing")
        return path

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in STRIPPED_ENV}
        env["MAX_THINKING_TOKENS"] = str(self.settings.thinking_tokens)
        return env

    async def stream(self, system_prompt: str, user_prompt: str, model: str,
                     partial: bool = True) -> AsyncIterator[Event]:
        binary = self._binary()
        async with self._sem:
            fd, sys_path = tempfile.mkstemp(suffix=".txt", dir=self._workdir)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(system_prompt)
            args = [binary, "-p", "--output-format", "stream-json", "--verbose",
                    "--system-prompt-file", sys_path, "--tools", "", "--safe-mode",
                    "--strict-mcp-config", "--disable-slash-commands",
                    "--no-session-persistence", "--permission-prompts", "none",
                    "--model", model]
            if partial:
                args.append("--include-partial-messages")
            proc = await asyncio.create_subprocess_exec(
                *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, cwd=str(self._workdir), env=self._env(),
                limit=16 * 1024 * 1024)
            stderr_buf: list[bytes] = []

            async def feed() -> None:
                try:
                    proc.stdin.write(user_prompt.encode("utf-8"))
                    await proc.stdin.drain()
                    proc.stdin.close()
                except (ConnectionError, OSError):
                    pass

            async def drain_err() -> None:
                assert proc.stderr
                while chunk := await proc.stderr.read(65536):
                    stderr_buf.append(chunk)

            tasks = [asyncio.create_task(feed()), asyncio.create_task(drain_err())]
            try:
                async with asyncio.timeout(self.settings.timeout_seconds):
                    async for ev in self._events(proc, stderr_buf):
                        yield ev
            except TimeoutError:
                raise GersemError(504, f"Claude CLI timed out after {self.settings.timeout_seconds:.0f}s",
                                  "api_error", code="timeout") from None
            finally:
                # Everything before the first await must run even if this task is cancelled:
                # under anyio's level-triggered cancellation every later await re-raises.
                if proc.returncode is None:
                    proc.kill()
                for t in tasks:
                    t.cancel()
                _unlink_quietly(sys_path)
                try:
                    await asyncio.wait_for(proc.wait(), 10)
                except (TimeoutError, asyncio.CancelledError):
                    pass
                _unlink_quietly(sys_path)  # again: Windows may hold the file until the process is gone

    async def _events(self, proc, stderr_buf: list[bytes]) -> AsyncIterator[Event]:
        assert proc.stdout
        accumulated: list[str] = []
        final: dict | None = None
        while line := await proc.stdout.readline():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = d.get("type")
            if kind == "stream_event":
                e = d.get("event", {})
                delta = e.get("delta", {})
                if e.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                    accumulated.append(delta["text"])
                    yield TextDelta(delta["text"])
            elif kind == "result":
                final = d
        await proc.wait()
        stderr = b"".join(stderr_buf).decode("utf-8", "replace")
        if final is None:
            raise GersemError(502, f"Claude CLI exited ({proc.returncode}) without a result: {stderr.strip()[:500]}",
                              "api_error", code="claude_error")
        if final.get("is_error"):
            raise _error_from_result(final, stderr)
        text = final.get("result")
        if not isinstance(text, str):
            text = "".join(accumulated)
        yield Finished(RunResult(text=text, usage=final.get("usage") or {}, stop_reason=final.get("stop_reason")))
