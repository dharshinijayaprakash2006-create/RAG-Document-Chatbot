"""Stage 7 + 8 - The RAG question-answer workflow built with LangGraph.

Flow:  retrieve -> (chunks found?) -> generate -> END
                         |
                         +-> no_answer -> END
"""
import os
from typing import TypedDict, List, Optional

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from backend.retriever import retrieve

load_dotenv()


class RAGState(TypedDict):
    question: str
    source: Optional[str]
    chunks: List[dict]
    answer: str


def call_llm(prompt):
    """Send the prompt to Gemini, Claude or Ollama, based on LLM_PROVIDER in .env."""
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0,
        )
        response = llm.invoke(prompt)
        content = response.content
        # Some versions return a list of parts instead of a plain string
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return content

    if provider == "claude":
        import anthropic
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from .env
        message = client.messages.create(
            model=os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    import requests
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    response = requests.post(
        f"{host}/api/generate",
        json={
            "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
            "prompt": prompt,
            "stream": False,
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["response"]


def retrieve_node(state):
    chunks = retrieve(state["question"], k=4, source=state.get("source"))
    return {"chunks": chunks}


def route_after_retrieve(state):
    if len(state["chunks"]) == 0:
        return "no_answer"
    return "generate"


def no_answer_node(state):
    return {"answer": "I could not find this information in the uploaded documents."}


def generate_node(state):
    context = ""
    for c in state["chunks"]:
        context += f"[{c['source']}, page {c['page']}]\n{c['text']}\n\n"

    prompt = (
        "You are a helpful assistant. Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you could not find it in the documents.\n\n"
        f"Context:\n{context}\n"
        f"Question: {state['question']}\n\nAnswer:"
    )
    try:
        answer = call_llm(prompt)
    except Exception as e:
        answer = f"Error while generating the answer: {e}"
    return {"answer": answer}


def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("no_answer", no_answer_node)

    graph.set_entry_point("retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"generate": "generate", "no_answer": "no_answer"},
    )
    graph.add_edge("generate", END)
    graph.add_edge("no_answer", END)
    return graph.compile()


rag_graph = build_graph()


def ask(question, source=None):
    result = rag_graph.invoke({
        "question": question,
        "source": source,
        "chunks": [],
        "answer": "",
    })
    sources = [
        {"source": c["source"], "page": c["page"], "text": c["text"]}
        for c in result["chunks"]
    ]
    return {"answer": result["answer"], "sources": sources}