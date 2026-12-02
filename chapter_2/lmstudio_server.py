import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Point to the local server
client = OpenAI(base_url="http://localhost:1234/v1", api_key="not-needed")

completion = client.chat.completions.create(
  # LM Studio can serve several models at once, so the request must name one
  # (the original sample's "local-model" only worked with a single model loaded).
  model=os.getenv("OPENAI_MODEL", "qwen2.5-7b-instruct"),
  messages=[
    {"role": "system", "content": "Always answer in rhymes."},
    {"role": "user", "content": "Introduce yourself."}
  ],
  temperature=0.7,
)

print(completion.choices[0].message)
