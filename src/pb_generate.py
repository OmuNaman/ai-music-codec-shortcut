"""Driver for PaperBanana `generate` with runtime fixes for the June-2026 thinking models.

WHY THIS EXISTS (no site-packages files are modified — all fixes are in-memory monkeypatches):
  * PaperBanana's Gemini VLM provider does `return response.text` with max_output_tokens=4096.
    gemini-3.1-pro-preview is a THINKING model: the 4096 budget is consumed by the hidden
    reasoning pass, no answer part is produced, and `response.text` RAISES ValueError ->
    tenacity retries 8x -> RetryError[ValueError]. Fix: big token floor + walk the candidate
    parts and concatenate non-empty, non-thought text (the answer part can carry a
    thought_signature that nulls the `.text` quick-accessor).
  * The Nano-Banana-Pro image model (gemini-3-pro-image, GA) interleaves a reasoning pass, so
    request both TEXT+IMAGE modalities and pick the image part out of the response.

Usage:
  py -3.13 pb_generate.py -i descriptions/fig_x.txt -c "caption" -o output/fig_x.png -n 2
"""
import argparse
import asyncio
import base64
import shutil
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

# ── monkeypatch the VLM provider (thinking-model safe) BEFORE building the pipeline ──
from paperbanana.providers.vlm import gemini as _vlmmod
from paperbanana.core.utils import image_to_base64


async def _vlm_generate(self, prompt, images=None, system_prompt=None,
                        temperature=1.0, max_tokens=4096, response_format=None):
    from google.genai import types
    client = self._get_client()
    contents = []
    if images:
        for img in images:
            b64 = image_to_base64(img)
            contents.append(types.Part.from_bytes(data=base64.b64decode(b64),
                                                  mime_type="image/png"))
    contents.append(prompt)
    config = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max(max_tokens, 32768),   # room for the thinking pass + answer
    )
    if system_prompt:
        config.system_instruction = system_prompt
    if response_format == "json":
        config.response_mime_type = "application/json"
    response = client.models.generate_content(model=self._model, contents=contents, config=config)
    try:
        text = response.text
    except Exception:
        text = None
    if not text:
        chunks = []
        for cand in (getattr(response, "candidates", None) or []):
            content = getattr(cand, "content", None)
            for part in (getattr(content, "parts", None) or []):
                if getattr(part, "thought", False):
                    continue
                t = getattr(part, "text", None)
                if t:
                    chunks.append(t)
        text = "".join(chunks)
    return text or ""


_vlmmod.GeminiVLM.generate = _vlm_generate

# ── monkeypatch the image provider: request TEXT+IMAGE for the thinking image model ──
from paperbanana.providers.image_gen import google_imagen as _imgmod


async def _img_generate(self, prompt, negative_prompt=None, width=1024, height=1024, seed=None):
    from google.genai import types
    self._get_client()
    if negative_prompt:
        prompt = f"{prompt}\n\nAvoid: {negative_prompt}"
    config = types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        image_config=types.ImageConfig(
            aspect_ratio=self._aspect_ratio(width, height),
            image_size=self._image_size(width, height),
        ),
    )
    response = self._client.models.generate_content(model=self._model, contents=prompt, config=config)
    parts = None
    if getattr(response, "candidates", None):
        parts = response.candidates[0].content.parts
    else:
        parts = getattr(response, "parts", None)
    if not parts:
        raise ValueError("Gemini image response had no content parts.")
    for part in parts:
        if hasattr(part, "as_image"):
            try:
                img = part.as_image()
                if img is not None:
                    return img
            except Exception:
                pass
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            data = inline.data
            image_bytes = base64.b64decode(data) if isinstance(data, str) else data
            return Image.open(BytesIO(image_bytes))
    raise ValueError("Gemini image response did not contain image data.")


_imgmod.GoogleImagenGen.generate = _img_generate

# ── now build + run the pipeline ──
from paperbanana.core.config import Settings
from paperbanana.core.types import DiagramType, GenerationInput
from paperbanana.core.pipeline import PaperBananaPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-c", "--caption", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("-n", "--iterations", type=int, default=2)
    ap.add_argument("--vlm-model", default="gemini-3.1-pro-preview")
    ap.add_argument("--image-model", default="gemini-3-pro-image")
    args = ap.parse_args()

    # load GOOGLE_API_KEY from the project-root .env (walk up)
    here = Path(__file__).resolve()
    for d in [here.parent, *here.parents]:
        env = d / ".env"
        if env.exists():
            load_dotenv(env)
            break
    load_dotenv()

    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    gen_dir = out.parent / "_pb_runs"
    gen_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        vlm_model=args.vlm_model,
        image_model=args.image_model,
        refinement_iterations=args.iterations,
        output_dir=str(gen_dir),
    )
    gen_input = GenerationInput(
        source_context=Path(args.input).read_text(encoding="utf-8"),
        communicative_intent=args.caption,
        diagram_type=DiagramType.METHODOLOGY,
    )

    print(f"[pb] VLM={args.vlm_model}  IMAGE={args.image_model}  iters={args.iterations}")
    pipeline = PaperBananaPipeline(settings=settings)
    result = asyncio.run(pipeline.generate(gen_input))
    print("[pb] run image_path:", result.image_path)

    src = Path(result.image_path)
    if src.exists():
        shutil.copy2(src, out)
        print("WROTE", out)
    else:
        print("ERROR: no final image produced")


if __name__ == "__main__":
    main()
