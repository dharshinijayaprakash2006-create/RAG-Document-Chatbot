"""Stage 6/7 - Find the chunks most related to a question."""
from backend.embeddings import embed_query
from backend.vector_store import search

# Chunks with a cosine distance above this are treated as "not related".
MAX_DISTANCE = 0.85


def retrieve(question, k=4, source=None):
    vector = embed_query(question)
    results = search(vector, k=k, source=source)
    return [r for r in results if r["distance"] <= MAX_DISTANCE]
