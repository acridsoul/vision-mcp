"""Smoke-test the vision-mcp `analyze_image` tool without running the MCP server.

Generates a tiny test image, calls the tool function directly, and prints the
vision model's response. Useful to confirm the server + OpenRouter key work
before registering with OpenCode.

Run from the project root:

    venv/bin/python scripts/test_server.py [path/to/image.png]

If no image path is given, a small generated PNG is used.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make the package importable when running the script directly.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vision_mcp.server import analyze_image  # noqa: E402


def _make_test_image(path: Path) -> Path:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (320, 160), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 310, 150], outline="black", width=3)
    draw.text((40, 60), "vision-mcp test", fill="red")
    draw.line([(20, 120), (300, 120)], fill="blue", width=2)
    img.save(path, "PNG")
    return path


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    if arg:
        image_path = Path(arg).expanduser()
        if not image_path.is_file():
            print(f"ERROR: {image_path} not found", file=sys.stderr)
            sys.exit(1)
    else:
        image_path = ROOT / "test_images" / "smoke_test.png"
        _make_test_image(image_path)
        print(f"Generated test image: {image_path}")

    if not os.environ.get("OPENROUTER_API_KEY"):
        print("WARNING: OPENROUTER_API_KEY not set in env; .env should still load it.")

    print(f"Calling analyze_image(image_path={image_path!r}) ...\n")
    result = analyze_image(
        image_path=str(image_path),
        prompt="What text and shapes are in this image? Answer in one sentence.",
    )
    print("RESULT:")
    print(result)


if __name__ == "__main__":
    main()
