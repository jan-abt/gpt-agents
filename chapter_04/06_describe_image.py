"""
Describe an image with a vision model.

In the book this is a "skill" for AutoGen Studio (section 4.1): a plain Python
function with a description that the Studio's agents can call as a tool. The
book's version sent the image to OpenAI's GPT-4 Turbo with `requests`.

Our local LM Studio models only read text, so this version uses Gemini's free
tier, which can see images and accepts the same OpenAI-style request. Settings
come from chapter_04/.env (gitignored), copied from chapter_02/.env.example's
Gemini block: OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL.

The one new idea: a user message's "content" can be a LIST of parts, here a
text part (the question) and an image part (the image as base64 text in a
data: URL, because JSON can only carry text).

Run it from the repo root (the image goes to Google's servers):
    (cd chapter_04 && python 06_describe_image.py)
    (cd chapter_04 && python 06_describe_image.py some_other_picture.jpg)
"""
import base64
import mimetypes
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

FREE_TIER_NOTE = (
    "Note: Gemini's free tier allows only about 20 requests per day per model, and each run "
    "of this script uses one.\nIf you get error 429, you've hit the limit: wait until tomorrow, "
    "or set OPENAI_MODEL in chapter_04/.env to another model, e.g. gemini-flash-lite-latest."
)


def describe_image(image_path: str = "animals.png") -> str:
    """
    Uses a vision model to inspect and describe the contents of the image.

    :param image_path: str, the image file to describe (relative to chapter_04).
    """
    path = HERE / image_path

    # The image as text: base64 turns its bytes into letters JSON can carry.
    # (The book labelled every image "image/jpeg"; this uses the real type.)
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    base64_image = base64.b64encode(path.read_bytes()).decode("utf-8")

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL"),
        messages=[
            {
                "role": "user",
                "content": [  # a list of parts instead of one string
                    {"type": "text", "text": "What's in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{base64_image}"},
                    },
                ],
            }
        ],
        max_tokens=300,
    )
    return response.choices[0].message.content


def which_model_note() -> str:
    """Says which model and server this run uses, so it's clear it isn't the local one."""
    model, base_url = os.getenv("OPENAI_MODEL"), os.getenv("OPENAI_BASE_URL") or ""
    if "localhost" in base_url or "127.0.0.1" in base_url:
        return f"Using the LOCAL model {model} ({base_url}). It must be a vision model to see images."
    return (
        f"Using {model} on {base_url.split('/')[2] if '//' in base_url else base_url} "
        "(Gemini, NOT the local LM Studio model:\nour local models can't see images). "
        "The image is sent to Google's servers."
    )


def main():
    """Say which model is used, then describe the image (animals.png, or the one given)."""
    print(which_model_note())
    print(FREE_TIER_NOTE, "\n")
    print(describe_image(*sys.argv[1:2]))


# Runs only when you start this file directly (python 06_describe_image.py),
# not when another file imports it.
if __name__ == "__main__":
    main()
