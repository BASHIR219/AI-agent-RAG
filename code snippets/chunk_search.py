
import os
import json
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
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")

#Take one document and split it into chunks of section base on \n\n
def split_into_chunks(document):
    chunks = []
    chunk_id = 0
    for part in document["text"].split("\n\n"):
        part = part.strip()  # Ignore empty parts
        if part:
            chunks.append({
                "source": document["source"],
                "chunk_id": chunk_id,
                "text": part
            })
            chunk_id += 1
    return chunks
            

def create_chunks():
    documents = load_documents()
    chunks = []

    for document in documents:
        chunks.extend(split_into_chunks(document))

    return chunks

    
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
def generate_embeddings(chunks):
    for chunk in chunks:
        chunk["vector"] = get_embeddings(chunk["text"])
    return chunks

# STEP 3: Search for the most relevant chunks based on cosine similarity
def search(query, chunks, top_k=3):
    query_vector = get_embeddings(query)
    result = []
    for chunk in chunks:
        similarity = cosine_similarity(query_vector, chunk["vector"])
        result.append({
            "score": float(similarity),
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "size": len(chunk["text"])
        })

    # Sort by similarity in descending order
    result.sort(key=lambda x: x["score"], reverse=True)
    return result[:top_k]

def test(user_query, chunks, top_k=3):
    print("\nUser Query:", user_query)

    results = search(user_query, chunks, top_k)
    for result in results:
        print(f"{result['score']:.2f}, Source: {result['source']}, Size: {result['size']} characters")
        print("\n", result['text'])

def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=4)

def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

chunks = []

if os.path.exists(VECTOR_STORE_FILE):
    chunks = load_vector_store()
    print(f"Loaded {len(chunks)} chunks from the vector store.")
else:
    chunks = create_chunks()
    chunks = generate_embeddings(chunks)
    save_vector_store(chunks)
    print(f"Created and saved {len(chunks)} chunks to the vector store.")


print(f"Loaded {len(chunks)} chunks from the knowledge base.")      
user_query = "What are the benefits of Maternity leaves?"

test(user_query, chunks, top_k=3)