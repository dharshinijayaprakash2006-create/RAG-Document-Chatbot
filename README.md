# RAG Document Chatbot

Upload PDFs and ask questions. Answers come from your documents (Retrieval-Augmented Generation).

**Stack:** Python, FastAPI, LangChain (text splitter), LangGraph, ChromaDB, Sentence Transformers, PyPDF, Streamlit, Ollama / Claude.

## Flow
PDF -> extract text (PyPDF) -> chunks -> embeddings (MiniLM) -> ChromaDB
Question -> embed -> retrieve top chunks -> LangGraph (retrieve -> generate) -> LLM -> answer + sources

## Setup
1. `python -m venv venv` and activate it
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and choose the LLM (Ollama or Claude)
4. Ollama: install from ollama.com, then run `ollama pull llama3.2`

## Run (two terminals)
Terminal 1: `uvicorn backend.main:app --reload`
Terminal 2: `streamlit run frontend/app.py`

## Test
`python -m pytest`

## Limitations
- Scanned (image-only) PDFs are not supported (no OCR)
- Answer quality depends on the LLM used
