import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from dotenv import load_dotenv
import numpy as np
from openai import OpenAI

load_dotenv()

STRATEGIES = ("paragraph", "section")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def load_documents(folder=None):
    folder = Path(folder or os.getenv("KB_FOLDER", "knowledge_base"))
    return [
        {"source": path.name, "text": path.read_text(encoding="utf-8")}
        for path in sorted(folder.glob("*.txt"))
    ]


def split_into_chunks(document, strategy="paragraph"):
    for block in re.split(r"\n\s*\n", document["text"].strip()):
        if not block.strip():
            continue
        heading, separator, body = block.strip().partition("\n")
        passages = SENTENCE_BOUNDARY.split(body.strip()) if strategy == "section" and separator else [block.strip()]
        for passage in passages:
            text = f"{heading}\n{passage}" if strategy == "section" and separator else passage
            digest = hashlib.sha256(text.encode()).hexdigest()[:16]
            yield {
                "source": document["source"],
                "citation_id": f"{document['source']}#{digest}",
                "text": text,
            }


def create_chunks(documents, strategy):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    chunks = {}
    for document in documents:
        for chunk in split_into_chunks(document, strategy):
            chunks[chunk["citation_id"]] = chunk
    return list(chunks.values())


def get_embeddings(texts):
    client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"), timeout=15, max_retries=0)
    vectors = []
    for offset in range(0, len(texts), 32):
        response = client.embeddings.create(
            model=os.getenv("EMBEDDING_MODEL"),
            input=texts[offset:offset + 32],
        )
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
    return vectors


def load_vectors(chunks, cache_path, embed=get_embeddings):
    signature = {
        "version": 1,
        "model": os.getenv("EMBEDDING_MODEL"),
        "provider": os.getenv("BASE_URL"),
        "passages": [chunk["citation_id"] for chunk in chunks],
    }
    if cache_path is None:
        return embed([chunk["text"] for chunk in chunks])

    path = Path(cache_path)
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and cached.get("signature") == signature:
            vectors = cached.get("vectors")
            if isinstance(vectors, list) and len(vectors) == len(chunks):
                return vectors
    except (OSError, ValueError):
        pass

    vectors = embed([chunk["text"] for chunk in chunks])
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".json.tmp", delete=False) as temporary:
        try:
            json.dump({"signature": signature, "vectors": vectors}, temporary)
            temporary.flush()
            os.replace(temporary.name, path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    return vectors


def rank(chunks, vectors, query_vector, top_k=3):
    query = np.asarray(query_vector)
    query_norm = np.linalg.norm(query)
    if not query_norm:
        return []
    results = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        norm = np.linalg.norm(vector)
        if norm:
            score = float(np.dot(query, vector) / (query_norm * norm))
            results.append({**chunk, "score": score})
    return sorted(results, key=lambda result: -result["score"])[:top_k]


class KnowledgeBase:
    def __init__(self, documents, strategy="paragraph", cache_path=None, embed=get_embeddings):
        self.chunks = create_chunks(documents, strategy)
        self.embed = embed
        self.vectors = load_vectors(self.chunks, cache_path, embed) if self.chunks else []

    def search(self, query, top_k=3):
        if not self.chunks or not query.strip():
            return []
        return rank(self.chunks, self.vectors, self.embed([query])[0], top_k)
