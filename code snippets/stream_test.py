import os
import requests
from openai import OpenAI
from dotenv import load_dotenv

from tools import TOOLS

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model=os.getenv("MODEL"),
    messages=[
        {
            "role": "user",
            "content": "Explain what is Content addressable storage in simple words under 100 words. No need to mention number of words."
        },
    ],
    tools=TOOLS,
    stream=True,
)

full_response = ""

for chunk in stream:
    piece = chunk.choices[0].delta.content
    if chunk.choices[0].finish_reason is not None:
            break
    if piece:
        print(piece, end="", flush=True)
        full_response += piece

print("\n\nFull response:", full_response)

