"""Surgical, in-place image edit via a direct gemini-3-pro-image (Nano Banana Pro) call.

For a LOCALIZED defect in an already-good figure (a wrong label, a stray element, a strikethrough
in the wrong place), edit the existing PNG instead of regenerating from scratch — cheaper, and it
preserves the layout. Always keep a backup and visually verify the result.

Usage:
  py -3.13 edit_image.py -i output/fig.png -o output/fig.png -m "Change ONLY X; keep all else identical."
"""
import argparse
import base64
from io import BytesIO
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image


def load_key() -> str:
    import os
    k = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if k:
        return k
    here = Path(__file__).resolve()
    for d in [here.parent, *here.parents]:
        env = d / ".env"
        if env.exists():
            for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.upper().startswith(("GOOGLE_API_KEY", "GEMINI_API_KEY")) and "=" in s:
                    return s.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("No GOOGLE_API_KEY found.")


def aspect_of(w, h) -> str:
    r = w / h
    if r > 1.5:
        return "16:9"
    if r > 1.2:
        return "3:2"
    if r < 0.67:
        return "9:16"
    if r < 0.83:
        return "2:3"
    return "1:1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("-m", "--message", required=True, help="tight 'change ONLY X' instruction")
    ap.add_argument("--model", default="gemini-3-pro-image")
    args = ap.parse_args()

    src = Image.open(args.input).convert("RGB")
    w, h = src.size
    client = genai.Client(api_key=load_key())

    buf = BytesIO()
    src.save(buf, format="PNG")
    img_part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")

    instruction = (
        "You are editing an existing publication figure. " + args.message +
        " Preserve EVERYTHING else exactly: every box, label, word, color, arrow, font, position, "
        "and the pure white (#FFFFFF) background. Return the COMPLETE figure at the same size and "
        "aspect ratio, not a crop."
    )

    config = types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        image_config=types.ImageConfig(aspect_ratio=aspect_of(w, h), image_size="2K"),
    )
    resp = client.models.generate_content(model=args.model, contents=[instruction, img_part], config=config)

    parts = None
    if getattr(resp, "candidates", None):
        parts = resp.candidates[0].content.parts
    for part in (parts or []):
        pil = None
        # 1) raw inline bytes (most reliable)
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            data = inline.data
            b = base64.b64decode(data) if isinstance(data, str) else data
            pil = Image.open(BytesIO(b))
        # 2) as_image() — may return a PIL Image OR a google.genai types.Image
        if pil is None and hasattr(part, "as_image"):
            try:
                obj = part.as_image()
            except Exception:
                obj = None
            if obj is not None:
                if hasattr(obj, "convert"):           # already PIL
                    pil = obj
                elif getattr(obj, "image_bytes", None):  # genai types.Image
                    pil = Image.open(BytesIO(obj.image_bytes))
        if pil is not None:
            pil.convert("RGB").save(args.output, format="PNG")
            print("WROTE", args.output, pil.size)
            return
    raise SystemExit("No image returned from edit call.")


if __name__ == "__main__":
    main()
