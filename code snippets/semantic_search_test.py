
import os
import numpy
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
) 

def get_embeddings(input_texts):
    response = client.embeddings.create(
        model=os.getenv("EMBEDDING_MODEL"),
        input=input_texts
    )
    return response.data[0].embedding

def cosine_similarity(A, B):
    dot_product = numpy.dot(A, B)
    norm_A = numpy.linalg.norm(A)
    norm_B = numpy.linalg.norm(B)
    return dot_product / (norm_A * norm_B)

texts1 = "Python is a good programming language."
texts2 = "Python is use to develop AI applications."
texts3 = "I love to play football on weekends."

embedding1 = get_embeddings(texts1)
embedding2 = get_embeddings(texts2)
embedding3 = get_embeddings(texts3)

similarity1 = cosine_similarity(embedding1, embedding2)
similarity2 = cosine_similarity(embedding1, embedding3)

print(f"Similarity between '{texts1}' and '{texts2}': {similarity1:.2f}")
print(f"Similarity between '{texts1}' and '{texts3}': {similarity2:.2f}")

