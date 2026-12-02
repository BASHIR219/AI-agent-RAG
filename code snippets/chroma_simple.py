
import chromadb
import os
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

BASE_URL = os.getenv("BASE_URL")
API_KEY = os.getenv("API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
)

def get_embedding(text):
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding

chunks = {
    "c1": "Leave Policy - Casual Leave Every employee at Zorvex Technologies gets 12 days of casual leave per year. Casual leave must be applied at least one day in advance and cannot be carried forward.",
    "c2": "Leave Policy - Earned Leave Employees earn 1.5 days of earned leave per month, which is 18 days per year. Up to 30 days of earned leave can be carried forward to the next year.",
    "c3": "Leave Policy - Sick Leave Employees get 10 days of paid sick leave per year. A medical certificate is required if sick leave exceeds 2 consecutive days.",
    "c4": "Leave Policy - Maternity and Paternity Leave Maternity leave is 26 weeks of paid leave. Paternity leave is 10 working days and must be taken within 3 months of the child's birth."
}

ids = list(chunks.keys())   
documents = list(chunks.values())

embeddings = []

for doc in documents:
    embedding = get_embedding(doc)
    embeddings.append(embedding)

chroma = chromadb.PersistentClient(path="./chroma_db")

zorvext_collection = chroma.get_or_create_collection(
    name="zorvext_collection",
    configuration={
        "hnsw": {
            "space": "cosine",
        }
    }
)

zorvext_collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings
)

query_text = "What is the leave policy for casual leave?"

result = zorvext_collection.query(
    query_embeddings=[get_embedding(query_text)],
    n_results=1
)

print(result["documents"][0][0])




