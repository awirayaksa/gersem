# Gersem

A thin local gateway that speaks the **OpenAI chat-completions protocol** and answers every request by running the
official **Claude Code CLI** (`claude -p`) with your logged-in **subscription**, so any
OpenAI-compatible client can be tested against Claude without an API key.

- Local, single-user, testing only. Binds to `127.0.0.1`. Usage counts against your Claude seat's limits.
- Gersem never reads or forwards your OAuth token. It only spawns `claude`, which uses its own stored login.
  `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_BASE_URL` are removed from the child's environment so a
  stray key can never be billed instead of the subscription.
- Claude runs text-only: `--tools ""` (no file/shell tools) and `--safe-mode` (no CLAUDE.md, hooks, plugins, MCP),
  in an empty working directory.

## Run

```
claude auth status        # must show authMethod: claude.ai
start-server.bat          # = uv run python -m gersem   (http://127.0.0.1:8787)
curl http://127.0.0.1:8787/health
```

Run it as a single process and **without `--reload`**: on Windows, reload/multi-worker mode switches to an event loop
that cannot spawn subprocesses.

## Endpoints

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | non-streaming and `stream: true` (SSE); `tools`, `tool_choice` (`none`/`required`/named), `response_format` (`json_object`, `json_schema` treated as JSON mode) |
| `GET /v1/models` | static: `sonnet`, `opus`, `haiku`, `fable` plus any names in `GERSEM_MODEL_MAP` |
| `GET /health` | runs `claude auth status`; `degraded` if not logged in with claude.ai |

Not implemented: `/v1/embeddings` (Claude has none), `/v1/responses`, `/v1/completions`, images/audio.

## Pointing a client at it

Configure any OpenAI-compatible client with:

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8787/v1` |
| Model | `sonnet` (or any name listed under Configuration) |
| API key | any non-empty placeholder, or `GERSEM_API_KEY` if you set one |
| Timeout | 180 s or more |

For example, with the official `openai` Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="unused", timeout=180)
reply = client.chat.completions.create(model="sonnet", messages=[{"role": "user", "content": "Hello"}])
print(reply.choices[0].message.content)
```

Embeddings are not provided; keep those on a separate service.

## Configuration (`.env`, prefix `GERSEM_`, see `.env.example`)

`HOST`, `PORT`, `API_KEY` (optional Bearer check), `DEFAULT_MODEL`, `MODEL_MAP` (JSON, e.g. `{"qwen2.5:14b":"sonnet"}`),
`MAX_CONCURRENCY` (default 4), `TIMEOUT_SECONDS` (default 600), `CLAUDE_BIN`, `THINKING_TOKENS` (default 0 = off).

Model names: Claude aliases/ids (`sonnet`, `claude-…`) pass through; anything else goes through `MODEL_MAP`, then
`DEFAULT_MODEL`. The response echoes the model name the client sent.

## How it works

Each request is one fresh `claude -p --output-format stream-json` process (about 2–3 s start-up). The OpenAI
`messages` become a system prompt plus a transcript on stdin. Tool calling is emulated in the prompt: the model emits
`<tool_call>{json}</tool_call>` blocks which are parsed into OpenAI `tool_calls`; a malformed block or invalid JSON in
JSON mode gets one automatic repair retry. Streaming without tools/JSON mode is live; with tools or JSON mode the
reply is buffered and then emitted as chunks.

## Known limitations

- `temperature`, `top_p`, `seed`, `stop` are ignored (Claude Code cannot set them), so `temperature: 0` is not deterministic.
- `max_tokens` is accepted but not enforced: the CLI's output cap also counts thinking tokens and returns no partial text.
  `finish_reason: "length"` is therefore never produced.
- Images in messages return HTTP 400.
- Concurrency is capped at `GERSEM_MAX_CONCURRENCY`; extra requests wait in a queue, and that wait counts
  against the client's own timeout. Raise the cap (subject to your plan's rate limits) or the timeout if you see timeouts.
- A non-streaming request whose client disconnects still runs to completion (streaming requests are cancelled and the
  CLI process is killed immediately).
- Prompt-level tool calling depends on the model following the format; argument validity is checked only for JSON shape
  and function name, not against the full JSON Schema.

## Tests

```
uv run pytest                              # offline: fake runner + captured CLI output (tests/fixtures)
uv run pytest tests/live -m live           # real subscription via the official openai SDK; server must be running
```
