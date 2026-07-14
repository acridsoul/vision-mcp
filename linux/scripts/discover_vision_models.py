"""List vision-capable models on OpenRouter with pricing, to pick a good default.

Run from the project root:

    venv/bin/python scripts/discover_vision_models.py

Requires OPENROUTER_API_KEY in the environment or in .env. Prints a ranked
table of models that accept image input, sorted by prompt price ascending
(cheapest first), and highlights a recommended default.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

# Load .env from project root.
root = Path(__file__).resolve().parent.parent
load_dotenv(root / ".env")

API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")

if not API_KEY:
    print("ERROR: OPENROUTER_API_KEY is not set. Put it in vision-mcp/.env first.", file=sys.stderr)
    sys.exit(1)


def fmt_price(per_million: float | None) -> str:
    if per_million is None:
        return "n/a"
    if per_million == 0:
        return "$0.00"
    if per_million < 1:
        return f"${per_million:.4f}"
    return f"${per_million:.2f}"


def main() -> None:
    url = f"{BASE_URL}/models"
    headers = {"Authorization": f"Bearer {API_KEY}"}
    print(f"Fetching {url} ...")
    with httpx.Client(timeout=60.0) as client:
        resp = client.get(url, headers=headers)
    if resp.status_code != 200:
        print(f"ERROR: HTTP {resp.status_code}: {resp.text[:500]}", file=sys.stderr)
        sys.exit(1)

    data = resp.json().get("data", [])

    vision = []
    for m in data:
        arch = m.get("architecture", {}) or {}
        modalities = arch.get("input_modalities", []) or []
        if "image" not in modalities:
            continue
        pricing = m.get("pricing", {}) or {}
        prompt = pricing.get("prompt")
        completion = pricing.get("completion")
        image_price = pricing.get("image")
        vision.append(
            {
                "id": m.get("id", "?"),
                "name": m.get("name", m.get("id", "?")),
                "context": m.get("context_length") or 0,
                "prompt": float(prompt) if prompt is not None else None,
                "completion": float(completion) if completion is not None else None,
                "image": float(image_price) if image_price is not None else None,
            }
        )

    if not vision:
        print("No vision-capable models found.", file=sys.stderr)
        sys.exit(1)

    # Sort cheapest prompt price first; None goes last.
    vision.sort(key=lambda x: (x["prompt"] is None, x["prompt"] or 0))

    print(f"\nFound {len(vision)} vision-capable models.\n")
    header = f"{'MODEL ID':<48} {'CONTEXT':>10} {'PROMPT/M':>11} {'COMPL/M':>10} {'IMAGE/M':>10}"
    print(header)
    print("-" * len(header))
    for v in vision[:40]:
        print(
            f"{v['id']:<48} {v['context']:>10} "
            f"{fmt_price(v['prompt']):>11} {fmt_price(v['completion']):>10} "
            f"{fmt_price(v['image']):>10}"
        )
    if len(vision) > 40:
        print(f"... and {len(vision) - 40} more (showing cheapest 40 by prompt price).")

    # Recommend a default: prefer a known-good cheap one if present.
    preferred = [
        "google/gemini-2.5-flash",
        "google/gemini-2.0-flash-001",
        "openai/gpt-4o-mini",
        "meta-llama/llama-3.2-90b-vision-instruct",
        "qwen/qwen-2.5-vl-72b-instruct",
    ]
    ids = {v["id"] for v in vision}
    rec = next((p for p in preferred if p in ids), vision[0]["id"])
    print(f"\nRecommended default: {rec}")
    print(f"Set this in .env:  OPENROUTER_DEFAULT_MODEL={rec}")


if __name__ == "__main__":
    main()
