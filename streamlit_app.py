"""ClauseRAG: ask questions about contracts without sending them to the cloud."""

import tempfile
from pathlib import Path

import streamlit as st

from app import llm
from app.ingestion import process_document
from app.vectorstore import VectorStore

st.set_page_config(page_title="ClauseRAG", page_icon="📄", layout="wide")


@st.cache_resource
def get_store() -> VectorStore:
    return VectorStore()


def index_files(files) -> None:
    for file in files:
        with st.spinner(f"Indexing {file.name}..."):
            try:
                # The upload is only needed while its text is read, so it is not kept.
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / Path(file.name).name
                    path.write_bytes(file.getbuffer())
                    chunks = process_document(path)
                store.add_document(chunks)
                st.success(f"{file.name}: {len(chunks)} clauses indexed.")
            except ConnectionError:
                st.error("Ollama is not running. Start it and try again.")
            except Exception as error:
                st.error(f"Could not index {file.name}: {error}")


def show_sources(results: list[dict]) -> None:
    with st.expander("Sources"):
        for result in results:
            st.markdown(
                f"**{result['doc_name']}**, p.{result['page']} (score {result['score']:.2f})"
            )
            st.text(result["text"])


store = get_store()
messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.title("📄 ClauseRAG")
    st.caption("Runs on this computer. Your documents are not uploaded anywhere.")
    files = st.file_uploader(
        "Add documents", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Index documents", disabled=not files):
        index_files(files)

    documents = store.list_documents()
    selected = st.multiselect("Search only in (empty = all)", documents)
    for name in documents:
        label, button = st.columns([4, 1])
        label.text(name)
        if button.button("🗑", key=f"delete_{name}", help=f"Remove {name}"):
            store.delete_document(name)
            st.rerun()
    if st.button("Clear chat"):
        messages.clear()

st.header("Ask your documents")
if not documents:
    st.info("Add and index a document to start.")

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

if question := st.chat_input("Ask about your documents", disabled=not documents):
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            results = store.search(question, doc_names=selected)
            reply = st.write_stream(llm.stream_answer(question, results))
            show_sources(results)
            messages.append({"role": "assistant", "content": reply, "sources": results})
        except Exception as error:
            messages.pop()
            st.error(f"No answer: {error}. Check that Ollama is running with both models pulled.")
