"""Stage 2/3 - FastAPI backend: upload PDFs, list/delete them, ask questions."""
import os
import shutil

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from backend.document_loader import load_pdf
from backend.text_splitter import split_pages
from backend.vector_store import add_document, list_documents, delete_document
from backend.rag_workflow import ask

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="RAG Document Chatbot")


class Question(BaseModel):
    question: str
    source: str | None = None


@app.get("/")
def home():
    return {"message": "RAG Document Chatbot is running"}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    name = os.path.basename(file.filename or "")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        pages = load_pdf(path)
    except ValueError as e:
        os.remove(path)
        raise HTTPException(status_code=400, detail=str(e))

    chunks = split_pages(pages)
    count = add_document(name, chunks)
    return {"filename": name, "pages": len(pages), "chunks": count}


@app.get("/documents")
def documents():
    return {"documents": list_documents()}


@app.delete("/documents/{name}")
def remove(name: str):
    delete_document(name)
    path = os.path.join(UPLOAD_DIR, os.path.basename(name))
    if os.path.exists(path):
        os.remove(path)
    return {"deleted": name}


@app.post("/ask")
def ask_question(body: Question):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question is empty.")
    if len(list_documents()) == 0:
        raise HTTPException(status_code=400, detail="Upload a PDF first.")
    return ask(body.question, body.source)
