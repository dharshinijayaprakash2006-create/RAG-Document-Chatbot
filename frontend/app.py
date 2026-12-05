"""Stage 9 - Streamlit chat interface."""
import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Document Chatbot", page_icon="📄")
st.title("📄 RAG Document Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []


def get_documents():
    try:
        return requests.get(f"{API}/documents", timeout=10).json()["documents"]
    except Exception:
        return None


# ---------- Sidebar: upload and document list ----------
with st.sidebar:
    st.header("Your documents")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded is not None and st.button("Process PDF"):
        with st.spinner("Reading and indexing the PDF..."):
            files = {"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
            r = requests.post(f"{API}/upload", files=files, timeout=600)
        if r.status_code == 200:
            info = r.json()
            st.success(f"Done: {info['pages']} pages, {info['chunks']} chunks")
        else:
            st.error(r.json().get("detail", "Upload failed"))

    docs = get_documents()
    if docs is None:
        st.error("Backend is not running. Start it with: uvicorn backend.main:app --reload")
        docs = []

    for d in docs:
        col1, col2 = st.columns([4, 1])
        col1.write(f"📘 {d}")
        if col2.button("🗑", key=f"del_{d}"):
            requests.delete(f"{API}/documents/{d}", timeout=30)
            st.rerun()

    choice = st.selectbox("Search in", ["All documents"] + docs)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Chat history ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"**{s['source']} - page {s['page']}**")
                    st.caption(s["text"])

# ---------- New question ----------
question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            body = {
                "question": question,
                "source": None if choice == "All documents" else choice,
            }
            try:
                r = requests.post(f"{API}/ask", json=body, timeout=600)
                if r.status_code == 200:
                    data = r.json()
                    answer, sources = data["answer"], data["sources"]
                else:
                    answer, sources = r.json().get("detail", "Something went wrong."), []
            except Exception as e:
                answer, sources = f"Could not reach the backend: {e}", []
        st.write(answer)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s['source']} - page {s['page']}**")
                    st.caption(s["text"])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
