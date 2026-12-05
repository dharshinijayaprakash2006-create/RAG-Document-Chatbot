"""Stage 6 - Store and search embeddings in ChromaDB."""
import chromadb
from backend.embeddings import embed_texts

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"},
)


def add_document(doc_name, chunks):
    """Save all chunks of one document (replaces the old copy if it exists)."""
    delete_document(doc_name)
    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts)
    ids = [f"{doc_name}_{c['chunk']}" for c in chunks]
    metadatas = [
        {"source": doc_name, "page": c["page"], "chunk": c["chunk"]} for c in chunks
    ]
    collection.add(ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas)
    return len(chunks)


def search(query_vector, k=4, source=None):
    where = {"source": source} if source else None
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=k,
        where=where,
    )
    found = []
    for i in range(len(result["ids"][0])):
        found.append({
            "text": result["documents"][0][i],
            "source": result["metadatas"][0][i]["source"],
            "page": result["metadatas"][0][i]["page"],
            "distance": result["distances"][0][i],
        })
    return found


def list_documents():
    data = collection.get(include=["metadatas"])
    names = sorted({m["source"] for m in data["metadatas"]})
    return names


def delete_document(doc_name):
    collection.delete(where={"source": doc_name})
