import asyncio
import json
import re
import time
from collections.abc import AsyncIterator

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from . import respond
from .config import CLAUDE_ALIASES, Settings, get_settings, resolve_model
from .errors import GersemError
from .runner import ClaudeRunner, Finished, RunResult, TextDelta
from .schemas import ChatRequest
from .toolcalls import ParsedReply, ToolCallError, parse_reply
from .translate import Prompts, build_prompts, repair_prompt

FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def clean_json(text: str) -> str:
    """Return text holding exactly one JSON value; raise ValueError if none can be recovered."""
    t = FENCE_RE.sub("", text.strip()).strip()
    candidates = [t]
    start, end = t.find("{"), t.rfind("}")
    if 0 <= start < end:
        candidates.append(t[start:end + 1])
    for c in candidates:
        try:
            json.loads(c)
            return c
        except json.JSONDecodeError:
            continue
    raise ValueError("reply is not valid JSON")


async def run_to_end(runner, system: str, user: str, model: str) -> RunResult:
    async for ev in runner.stream(system, user, model, partial=False):
        if isinstance(ev, Finished):
            return ev.result
    raise GersemError(502, "Claude CLI produced no result", "api_error", code="claude_error")


def _interpret(p: Prompts, text: str) -> ParsedReply:
    if p.tools:
        return parse_reply(text, p.tools)
    if p.json_mode:
        return ParsedReply(content=clean_json(text))
    return ParsedReply(content=text)


async def produce(runner, p: Prompts, model: str) -> tuple[ParsedReply, dict, str | None]:
    """Run to completion, with one repair retry for malformed tool calls / JSON."""
    res = await run_to_end(runner, p.system, p.user, model)
    usage = res.usage
    try:
        return _interpret(p, res.text), usage, res.stop_reason
    except (ToolCallError, ValueError) as e:
        retry = await run_to_end(runner, p.system, repair_prompt(p.user, res.text, str(e)), model)
        usage = respond.merge_cli_usage(usage, retry.usage)
        try:
            return _interpret(p, retry.text), usage, retry.stop_reason
        except (ToolCallError, ValueError):
            return ParsedReply(content=retry.text), usage, retry.stop_reason


def create_app(settings: Settings | None = None, runner=None) -> FastAPI:
    settings = settings or get_settings()
    runner = runner or ClaudeRunner(settings)
    app = FastAPI(title="Gersem", docs_url="/docs")

    async def check_auth(authorization: str | None = Header(default=None)) -> None:
        if settings.api_key and authorization != f"Bearer {settings.api_key}":
            raise GersemError(401, "Invalid API key", "invalid_request_error", code="invalid_api_key")

    @app.exception_handler(GersemError)
    async def _gersem_error(_: Request, exc: GersemError):
        return JSONResponse(exc.body(), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return JSONResponse(GersemError(400, f"Invalid request: {msg}").body(), status_code=400)

    @app.get("/health")
    async def health():
        info = {"status": "ok", "claude_bin": settings.claude_bin}
        try:
            proc = await asyncio.create_subprocess_exec(
                runner._binary(), "auth", "status", stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE)
            out, _ = await asyncio.wait_for(proc.communicate(), 20)
            d = json.loads(out)
            info.update(logged_in=d.get("loggedIn"), auth_method=d.get("authMethod"),
                        subscription_type=d.get("subscriptionType"))
            if not d.get("loggedIn") or d.get("authMethod") != "claude.ai":
                info["status"] = "degraded"
                info["warning"] = "Claude Code is not logged in with a claude.ai subscription"
        except Exception as e:  # health must never raise
            info.update(status="error", error=str(e))
        return info

    @app.get("/v1/models", dependencies=[Depends(check_auth)])
    async def models():
        ids = list(dict.fromkeys([*CLAUDE_ALIASES, *settings.model_map.keys()]))
        return {"object": "list", "data": [
            {"id": i, "object": "model", "created": 0, "owned_by": "gersem"} for i in ids]}

    @app.post("/v1/chat/completions", dependencies=[Depends(check_auth)])
    async def chat(req: ChatRequest):
        p = build_prompts(req.messages, req.tools, req.tool_choice, req.response_format)
        model = resolve_model(req.model, settings)
        echo_model = req.model or model

        if req.stream:
            if p.tools or p.json_mode:
                return await _buffered_stream(runner, p, model, echo_model)
            return await _live_stream(runner, p, model, echo_model, req.stream_options)

        reply, usage, stop = await produce(runner, p, model)
        return JSONResponse(respond.completion(echo_model, reply, usage, stop))

    return app


def _headers() -> dict:
    return {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class GuardedStreamingResponse(StreamingResponse):
    """Always closes the generator chain (and so kills the claude child) when the client disconnects.

    Starlette/uvicorn raise out of the send loop on disconnect without closing the body iterator,
    which would leave the CLI process running and its temp prompt file behind.
    """

    def __init__(self, content, *, closers=(), **kwargs):
        super().__init__(content, **kwargs)
        self._closers = closers

    async def __call__(self, scope, receive, send):
        main = asyncio.ensure_future(super().__call__(scope, receive, send))

        async def watch_disconnect() -> None:
            while True:
                msg = await receive()
                if msg["type"] == "http.disconnect":
                    return
                await asyncio.sleep(0.05)

        watcher = asyncio.ensure_future(watch_disconnect())
        try:
            done, _ = await asyncio.wait({main, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if main in done:
                main.result()
        finally:
            for t in (main, watcher):
                if not t.done():
                    t.cancel()
            await asyncio.gather(main, watcher, return_exceptions=True)
            for close in self._closers:
                try:
                    await close()
                except Exception:
                    pass


async def _live_stream(runner, p: Prompts, model: str, echo_model: str, stream_options) -> StreamingResponse:
    gen = runner.stream(p.system, p.user, model, partial=True)
    try:
        first = await anext(gen)  # surfaces CLI errors as a proper HTTP error before headers go out
    except StopAsyncIteration:
        first = None
    except BaseException:
        await gen.aclose()
        raise
    cid, created = respond.new_id(), int(time.time())
    include_usage = bool((stream_options or {}).get("include_usage"))

    async def body() -> AsyncIterator[str]:
        try:
            yield respond.sse(respond.chunk(cid, created, echo_model, {"role": "assistant", "content": ""}))
            pending = [first] if first is not None else []
            final: RunResult | None = None
            streamed = False
            while True:
                ev = pending.pop(0) if pending else await anext(gen, None)
                if ev is None:
                    break
                if isinstance(ev, TextDelta):
                    streamed = True
                    yield respond.sse(respond.chunk(cid, created, echo_model, {"content": ev.text}))
                elif isinstance(ev, Finished):
                    final = ev.result
            if final and not streamed and final.text:
                yield respond.sse(respond.chunk(cid, created, echo_model, {"content": final.text}))
            stop = respond.finish_reason(ParsedReply(None), final.stop_reason if final else None)
            yield respond.sse(respond.chunk(cid, created, echo_model, finish=stop))
            if include_usage and final:
                yield respond.sse(respond.chunk(cid, created, echo_model, usage=respond.map_usage(final.usage)))
        except GersemError as e:
            yield respond.sse(e.body())
        finally:
            await gen.aclose()
        yield respond.sse("[DONE]")

    it = body()
    return GuardedStreamingResponse(it, closers=(it.aclose, gen.aclose),
                                    media_type="text/event-stream", headers=_headers())


async def _buffered_stream(runner, p: Prompts, model: str, echo_model: str) -> StreamingResponse:
    reply, usage, stop = await produce(runner, p, model)
    cid, created = respond.new_id(), int(time.time())

    async def body() -> AsyncIterator[str]:
        yield respond.sse(respond.chunk(cid, created, echo_model, {"role": "assistant", "content": ""}))
        if reply.content:
            yield respond.sse(respond.chunk(cid, created, echo_model, {"content": reply.content}))
        for i, c in enumerate(reply.tool_calls):
            fn = c["function"]
            yield respond.sse(respond.chunk(cid, created, echo_model, {"tool_calls": [{
                "index": i, "id": c["id"], "type": "function",
                "function": {"name": fn["name"], "arguments": fn["arguments"]}}]}))
        yield respond.sse(respond.chunk(cid, created, echo_model, finish=respond.finish_reason(reply, stop)))
        yield respond.sse("[DONE]")

    return StreamingResponse(body(), media_type="text/event-stream", headers=_headers())


app = create_app()
