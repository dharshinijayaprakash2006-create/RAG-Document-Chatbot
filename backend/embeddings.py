"""Stage 5 - Convert text into embeddings (numbers) using Sentence Transformers."""
_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def embed_texts(texts):
    vectors = get_model().encode(texts, show_progress_bar=False)
    return vectors.tolist()


def embed_query(text):
    return embed_texts([text])[0]
