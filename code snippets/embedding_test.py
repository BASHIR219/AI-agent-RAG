
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
) 

response = client.embeddings.create(
    model=os.getenv("EMBEDDING_MODEL"),
    input=["Hello, world!", "This is a test of the embedding model."]
)   

for i, embedding in enumerate(response.data):
    print(f"Embedding for input {i}: {embedding.embedding[:3]}... (length: {len(embedding.embedding)})")

