"""vision-mcp server.

A local stdio MCP server that exposes an `analyze_image` tool. The tool reads an
image file from disk, encodes it as a base64 data URL, and sends it to a
vision-capable model on OpenRouter (https://openrouter.ai). The vision model's
textual answer is returned to the caller.

This lets any non-vision model inside OpenCode (DeepSeek, Kimi, MiniMax, etc.)
analyze images by calling this tool.

Configuration is read from a `.env` file in the project root (loaded with
python-dotenv) and/or from environment variables:

    OPENROUTER_API_KEY        (required)  Your OpenRouter API key.
    OPENROUTER_DEFAULT_MODEL  (optional)  Default vision model slug.
    OPENROUTER_MAX_TOKENS     (optional)  Max response tokens. Default 1024.
    OPENROUTER_BASE_URL       (optional)  Defaults to https://openrouter.ai/api/v1.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

# Load .env from the project root (cwd / CLAUDE_PROJECT_DIR / script parent).
for _candidate in (
    os.environ.get("CLAUDE_PROJECT_DIR"),
    os.getcwd(),
    str(Path(__file__).resolve().parent.parent),
):
    if _candidate:
        _env_path = Path(_candidate) / ".env"
        if _env_path.is_file():
            load_dotenv(_env_path)
            break

API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
DEFAULT_MODEL = os.environ.get("OPENROUTER_DEFAULT_MODEL", "google/gemini-2.5-flash").strip()
MAX_TOKENS = int(os.environ.get("OPENROUTER_MAX_TOKENS", "1024"))
BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")

# 20 MB safety cap on the raw image file.
MAX_IMAGE_BYTES = 20 * 1024 * 1024

# Image MIME types OpenRouter vision models accept.
ALLOWED_MIME = {"image/png", "image/jpeg", "image/webp", "image/gif"}

mcp = FastMCP("vision-mcp")

# Serializes OpenRouter API calls so only one image is processed at a time.
# This prevents parallel calls from overwhelming the client-side timeout.
_request_lock = threading.Lock()

# Number of retries on network/timeout errors before giving up.
_MAX_RETRIES = 1
# Seconds to wait before retrying after a failure.
_RETRY_BACKOFF_SECONDS = 5.0


def _err(message: str) -> str:
    """Return an error string the LLM can read inline."""
    return f"[vision-mcp error] {message}"


def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if mime in ALLOWED_MIME:
        return mime
    # Fall back by extension for robustness.
    ext = path.suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(ext, "image/png")


def _encode_image(path: Path) -> tuple[str, str]:
    """Read an image file and return (data_url, mime).

    Raises ValueError with a clear message on missing file, bad type, or size.
    """
    if not path.is_file():
        raise ValueError(f"image file not found: {path}")

    size = path.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise ValueError(
            f"image is {size / 1024 / 1024:.1f} MB; limit is "
            f"{MAX_IMAGE_BYTES / 1024 / 1024:.0f} MB. Resize or downscale first."
        )

    mime = _guess_mime(path)
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    data_url = f"data:{mime};base64,{b64}"
    return data_url, mime


def _call_openrouter(
    model: str,
    prompt: str,
    data_url: str,
    mime: str,
    max_tokens: int | None = None,
) -> str:
    """POST a chat completion with an image to OpenRouter and return the text.

    Acquires a module-level lock so only one HTTP request is in-flight at a time.
    Retries once on network/timeout errors with a 5-second backoff.
    """
    if not API_KEY:
        return _err(
            "OPENROUTER_API_KEY is not set. Add it to vision-mcp/.env "
            "or export it before starting the server."
        )

    effective_max_tokens = max_tokens if max_tokens is not None else MAX_TOKENS

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": effective_max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt or "Describe this image in detail."},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        # OpenRouter attribution conventions.
        "HTTP-Referer": "https://github.com/vision-mcp",
        "X-Title": "vision-mcp",
    }

    url = f"{BASE_URL}/chat/completions"

    # Acquire the lock so only one image is processed at a time.
    # If another call is in progress, this one waits — preventing
    # parallel requests from exceeding the MCP client timeout.
    with _request_lock:
        last_error: str | None = None
        for attempt in range(_MAX_RETRIES + 1):
            try:
                with httpx.Client(timeout=httpx.Timeout(120.0, connect=30.0)) as client:
                    resp = client.post(url, headers=headers, json=payload)
                break  # Request succeeded (even if HTTP error), no retry needed.
            except (httpx.RequestError, httpx.TimeoutException) as exc:
                last_error = str(exc)
                if attempt < _MAX_RETRIES:
                    sys.stderr.write(
                        f"[vision-mcp] request failed (attempt {attempt + 1}/"
                        f"{_MAX_RETRIES + 1}): {last_error}. "
                        f"Retrying in {_RETRY_BACKOFF_SECONDS}s...\n"
                    )
                    time.sleep(_RETRY_BACKOFF_SECONDS)
                    continue
                return _err(f"network error calling OpenRouter after {attempt + 1} attempts: {last_error}")

    if resp.status_code >= 400:
        # Surface a useful chunk of the error body without dumping everything.
        try:
            body = resp.json()
            msg = json.dumps(body, indent=2)[:1500]
        except Exception:
            msg = resp.text[:1500]
        return _err(f"OpenRouter returned HTTP {resp.status_code}: {msg}")

    try:
        data = resp.json()
        choice = data["choices"][0]["message"]["content"]
        if isinstance(choice, list):
            # Some models return content as a list of blocks.
            parts = [b.get("text", "") for b in choice if b.get("type") == "text"]
            text = "\n".join(p for p in parts if p)
            return text or _err("vision model returned empty content")
        return str(choice) if choice else _err("vision model returned empty content")
    except (KeyError, IndexError, ValueError) as exc:
        return _err(f"could not parse OpenRouter response: {exc}; body={resp.text[:800]}")


@mcp.tool()
def analyze_image(
    image_path: str,
    prompt: str = "Describe this image in detail.",
    model: str | None = None,
    max_tokens: int | None = None,
) -> str:
    """Analyze a local image file using a vision model on OpenRouter.

    This gives non-vision models (DeepSeek, Kimi, MiniMax, etc.) the ability to
    see and reason about images. The image is read from disk, base64-encoded,
    and sent to a vision-capable model; the model's textual answer is returned.

    Args:
        image_path: Absolute or relative path to a local image file
            (PNG, JPEG, WebP, or GIF). Up to ~20 MB.
        prompt: What you want to know about the image. Defaults to a general
            description. Be specific for better results, e.g.
            "What text is in this image?" or "Is this a chart? Summarize the data."
        model: OpenRouter vision model slug, e.g. "google/gemini-2.5-flash".
            If omitted, uses OPENROUTER_DEFAULT_MODEL from the environment.
        max_tokens: Optional override for max response tokens.

    Returns:
        The vision model's textual answer, or an error message prefixed with
        "[vision-mcp error]".
    """
    path = Path(image_path).expanduser()
    try:
        data_url, mime = _encode_image(path)
    except ValueError as exc:
        return _err(str(exc))

    chosen_model = (model or DEFAULT_MODEL).strip()
    if not chosen_model:
        return _err(
            "no model specified and OPENROUTER_DEFAULT_MODEL is unset. "
            "Pass a `model` argument or set OPENROUTER_DEFAULT_MODEL in .env."
        )

    return _call_openrouter(chosen_model, prompt, data_url, mime, max_tokens)


def main() -> None:
    # FastMCP.run() uses stdio transport by default, which is what OpenCode expects.
    mcp.run()


if __name__ == "__main__":
    main()
