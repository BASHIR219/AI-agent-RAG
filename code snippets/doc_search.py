
import os

from dotenv import load_dotenv
from numpy import sort
import numpy
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")

def get_embeddings(input_texts):
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=input_texts
    )
    return response.data[0].embedding

def cosine_similarity(A, B):
    dot_product = numpy.dot(A, B)
    norm_A = numpy.linalg.norm(A)
    norm_B = numpy.linalg.norm(B)
    return dot_product / (norm_A * norm_B)

#STEP 1: Load the documents from the knowledge base folder
def load_documents(folder=KB_FOLDER):
    documents = []
    for filename in sorted(os.listdir(folder)):
        if filename.endswith(".txt"):
            path = os.path.join(folder, filename)
            with open(path, "r", encoding="utf-8") as f:
                documents.append({
                    "source": filename,
                    "text": f.read()
                })
    return documents

#STEP 2: Generate embeddings for the documents
def generate_embeddings(documents):
    for doc in documents:
        doc["vector"] = get_embeddings(doc["text"])

    return documents

# STEP 3: Search for the most relevant document based on cosine similarity
def search(query, documents, top_k=3):
    query_vector = get_embeddings(query)
    result = []

    for doc in documents:
        similarity = cosine_similarity(query_vector, doc["vector"])
        result.append({
            "score": float(similarity),
            "source": doc["source"],
            "text": doc["text"],
            "size": len(doc["text"])
        })

    # Sort by similarity in descending order
    result.sort(key=lambda x: x["score"], reverse=True)
    return result[:top_k]

def test(user_query, documents, top_k=3):
    print("\nUser Query:", user_query)

    results = search(user_query, documents, top_k)
    for result in results:
        print(f"{result['score']:.4f}, Source: {result['source']}, Size: {result['size']} characters")


documents = load_documents()
documents = generate_embeddings(documents)

print(f"Loaded {len(documents)} documents from the knowledge base.")
user_query = "who is my best friend in the company?"
print(user_query)

test(user_query, documents, top_k=3)