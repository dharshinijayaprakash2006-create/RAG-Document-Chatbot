"""Stage 4 - Divide large text into small overlapping chunks."""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_pages(pages, chunk_size=800, chunk_overlap=150):
    """Return a list of {"text": ..., "page": ..., "chunk": ...}."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = []
    number = 0
    for p in pages:
        for piece in splitter.split_text(p["text"]):
            chunks.append({"text": piece, "page": p["page"], "chunk": number})
            number += 1
    return chunks
