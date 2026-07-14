# vision-mcp

A local [MCP](https://modelcontextprotocol.io) server that gives **any non-vision model in OpenCode** (DeepSeek, Kimi, MiniMax, Qwen, etc.) the ability to analyze images by forwarding them to a **vision-capable model on [OpenRouter](https://openrouter.ai)**.

The server exposes a single tool, `analyze_image`, that:

1. Reads a local image file from disk (PNG, JPEG, WebP, GIF; up to ~20 MB).
2. Base64-encodes it into a data URL.
3. Sends it to a vision model on OpenRouter's Chat Completions API.
4. Returns the vision model's textual answer to the calling agent.

Non-vision models call this tool whenever they need to "see" an image.

---

## Project layout

```
vision-mcp/
├── vision_mcp/
│   ├── __init__.py
│   └── server.py            # FastMCP stdio server + analyze_image tool
├── scripts/
│   ├── discover_vision_models.py   # List vision models + pricing (pick a default)
│   └── test_server.py              # Smoke-test the tool with a sample image
├── test_images/             # Generated/sample test images (gitignored)
├── venv/                    # Python virtualenv (gitignored)
├── requirements.txt
├── .env                     # Your API key + default model (gitignored, NOT committed)
├── .env.example             # Template for .env
├── .gitignore
└── README.md
```

---

## Setup

### 1. Create the virtualenv and install dependencies

```bash
cd /home/racer001/projects/vision-mcp
python3 -m venv venv
venv/bin/pip install --upgrade pip
venv/bin/pip install -r requirements.txt
```

### 2. Add your OpenRouter API key

Copy the template and edit `.env`:

```bash
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY=sk-or-v1-...  (from https://openrouter.ai/keys)
```

The key is loaded from `.env` by `python-dotenv` at server start, so it never
needs to go into the OpenCode config.

### 3. Pick a default vision model

```bash
venv/bin/python scripts/discover_vision_models.py
```

This lists vision-capable models on OpenRouter with pricing, cheapest first,
and prints a recommended default. Set it in `.env`:

```
OPENROUTER_DEFAULT_MODEL=google/gemini-2.5-flash
```

The `model` argument on the tool always overrides this default per-call.

### 4. Smoke-test the server

```bash
venv/bin/python scripts/test_server.py
```

Generates a small test image, calls `analyze_image` directly, and prints the
vision model's answer. If you see text describing the image, the server works.

---

## Register with OpenCode

Add the server to your OpenCode config at `~/.config/opencode/opencode.jsonc`:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "vision-mcp": {
      "type": "local",
      "command": ["/home/racer001/projects/vision-mcp/venv/bin/python", "-m", "vision_mcp.server"],
      "cwd": "/home/racer001/projects/vision-mcp",
      "enabled": true,
      "timeout": 60000
    }
  }
}
```

Notes:

- `timeout` is raised to 60000 ms (60s) because vision API calls exceed the
  5s default.
- The API key is read from `.env` inside the server, so no secrets are stored
  in the opencode config.
- The tool is callable in OpenCode as `vision-mcp_analyze_image`.

Verify registration:

```bash
opencode mcp list
```

---

## Usage

In any OpenCode session, ask a non-vision model to look at an image:

```
Read /home/racer001/projects/screenshot.png and tell me what error is shown. use vision-mcp
```

```
Compare the two charts at ./charts/q1.png and ./charts/q2.png. use the vision-mcp tool
```

The agent will call `analyze_image` with the file path(s) and your question,
and relay the vision model's answer.

### Tool signature

```python
analyze_image(
    image_path: str,            # local file path (png/jpg/webp/gif, <=20MB)
    prompt: str = "Describe this image in detail.",
    model: str | None = None,   # override OPENROUTER_DEFAULT_MODEL
    max_tokens: int | None = None,
) -> str
```

---

## Troubleshooting

- **`[vision-mcp error] OPENROUTER_API_KEY is not set`** — the server didn't
  find your key. Make sure `vision-mcp/.env` exists and has
  `OPENROUTER_API_KEY=sk-or-v1-...`, and that the opencode `cwd` points at the
  project root.
- **HTTP 401 / 403** — invalid or expired key. Generate a new one at
  https://openrouter.ai/keys.
- **HTTP 402** — out of credits. Top up at https://openrouter.ai/credits.
- **`image file not found`** — the path isn't readable by the server process.
  Use an absolute path.
- **Tool not showing in OpenCode** — run `opencode mcp list`; if the server is
  missing or errored, check the `command` path points at the venv python and
  that `venv/bin/python -m vision_mcp.server` runs without error in a shell.

---

## How it works

`vision_mcp/server.py` uses the official `mcp` Python SDK (`FastMCP`) over the
stdio transport — the standard for local MCP servers. When OpenCode spawns the
process, the server speaks MCP over stdin/stdout. The `analyze_image` tool is
registered via the `@mcp.tool()` decorator. On each call it reads + base64-
encodes the image, builds an OpenRouter chat completion with a `text` block
and an `image_url` block (data URL), POSTs to
`https://openrouter.ai/api/v1/chat/completions`, and returns the model's text.

References:

- OpenCode MCP docs: https://opencode.ai/docs/mcp-servers
- Claude Code MCP docs: https://code.claude.com/docs/en/mcp
- OpenRouter API: https://openrouter.ai/docs/api/reference
