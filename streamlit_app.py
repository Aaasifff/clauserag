"""
ClauseRAG — a local, offline legal document RAG assistant.

Run with: streamlit run streamlit_app.py
Requires Ollama running locally with `nomic-embed-text` and `llama3.2` pulled.
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
from app.ingestion import process_document
from app.vectorstore import VectorStore
from app import llm

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="ClauseRAG", page_icon="📄", layout="wide")


@st.cache_resource
def get_store():
    return VectorStore()


store = get_store()

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {role, content, citations}

# ---------------------------------------------------------------- Sidebar --
with st.sidebar:
    st.title("📄 ClauseRAG")
    st.caption("Offline legal document Q&A — grounded, cited, no hallucination.")

    st.subheader("Upload documents")
    uploaded_files = st.file_uploader(
        "PDF, DOCX, or TXT",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process & index"):
        progress = st.progress(0.0, text="Starting...")
        for i, f in enumerate(uploaded_files):
            path = os.path.join(UPLOAD_DIR, f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            progress.progress((i + 0.3) / len(uploaded_files), text=f"Extracting {f.name}...")
            chunks = process_document(path)
            progress.progress((i + 0.6) / len(uploaded_files), text=f"Embedding {f.name}...")
            store.add_chunks(chunks)
            progress.progress((i + 1) / len(uploaded_files), text=f"Indexed {f.name}")
        st.success(f"Indexed {len(uploaded_files)} document(s).")
        st.rerun()

    st.divider()
    st.subheader("Indexed documents")
    docs = store.list_documents()
    if docs:
        selected_docs = st.multiselect(
            "Filter search to (leave empty = all)", docs, default=[]
        )
        for d in docs:
            col1, col2 = st.columns([4, 1])
            col1.write(f"📄 {d}")
            if col2.button("🗑", key=f"del_{d}"):
                store.delete_document(d)
                st.rerun()
    else:
        selected_docs = []
        st.info("No documents indexed yet.")

    st.divider()
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------ Chat --
st.header("Ask your documents")

if not docs:
    st.info("Upload and index at least one document to start asking questions.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("Sources"):
                for c in msg["citations"]:
                    st.markdown(f"**{c['doc_name']}**, p.{c['page']} — score {c['score']:.2f}")
                    st.caption(c["text"][:300] + ("..." if len(c["text"]) > 300 else ""))

question = st.chat_input("Ask a question about your uploaded documents...")

if question and docs:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant clauses..."):
            retrieved = store.search(
                question, top_k=5, doc_filter=selected_docs or None
            )

        if not retrieved:
            answer = "The uploaded documents do not contain enough information to answer this question."
            st.markdown(answer)
        else:
            placeholder = st.empty()
            full_text = ""
            try:
                for part in llm.answer_question_stream(question, retrieved):
                    full_text += part
                    placeholder.markdown(full_text + "▌")
                placeholder.markdown(full_text)
                answer = full_text
            except Exception as e:
                st.error(
                    f"Couldn't reach Ollama ({e}). Make sure `ollama serve` is running "
                    f"and models are pulled (see README)."
                )
                answer = "Error: could not generate a response."

            with st.expander("Sources"):
                for c in retrieved:
                    st.markdown(f"**{c['doc_name']}**, p.{c['page']} — score {c['score']:.2f}")
                    st.caption(c["text"][:300] + ("..." if len(c["text"]) > 300 else ""))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "citations": retrieved if retrieved else []}
    )
