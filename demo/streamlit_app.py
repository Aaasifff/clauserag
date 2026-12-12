"""Public demo: the same search and prompt as the main app, with a small model in this process."""

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["CLAUSERAG_BACKEND"] = "embedded"  # must be set before app.llm is imported

from app import llm  # noqa: E402
from app.ingestion import UnreadableDocument, process_document  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

SAMPLES = ("service_agreement.txt", "office_lease.txt")
EXAMPLES = (
    "How much notice do I need to end the contract?",
    "How long does the client have to pay an invoice?",
    "Who fixes the air conditioning?",
    "Are pets allowed in the office?",
)
MAX_MB = 2
MAX_CLAUSES = 60
MAX_UPLOADS = 3

st.set_page_config(page_title="ClauseRAG demo", page_icon="📄", layout="wide")


def new_store() -> VectorStore:
    """Each visitor gets a private index in a temporary folder, with the samples in it."""
    folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    store = VectorStore(folder.name)
    store.folder = folder  # the folder is deleted when the visitor's session is dropped
    for name in SAMPLES:
        store.add_document(process_document(ROOT / "evals" / name))
    return store


def add_upload(file) -> None:
    uploaded = [name for name in store.list_documents() if name not in SAMPLES]
    if file.size > MAX_MB * 1024 * 1024:
        st.error(f"The demo takes files up to {MAX_MB} MB.")
        return
    if len(uploaded) >= MAX_UPLOADS:
        st.error(f"The demo holds {MAX_UPLOADS} uploads. Refresh the page to start again.")
        return
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / Path(file.name).name
            path.write_bytes(file.getbuffer())
            chunks = process_document(path)
    except UnreadableDocument as error:
        st.error(str(error))
        return
    except Exception:
        st.error(f"Could not read {file.name}.")
        return
    if len(chunks) > MAX_CLAUSES:
        st.error(f"This file has {len(chunks)} clauses. The demo takes up to {MAX_CLAUSES}.")
        return
    with st.spinner(f"Indexing {len(chunks)} clauses..."):
        store.add_document(chunks)
    st.success(f"{file.name}: {len(chunks)} clauses indexed.")


def show_sources(results: list[dict]) -> None:
    with st.expander("Sources"):
        for result in results:
            st.markdown(
                f"**{result['doc_name']}**, p.{result['page']} (score {result['score']:.2f})"
            )
            st.text(result["text"])


st.title("📄 ClauseRAG")
st.write("Ask about a contract. Answers cite the document, or say when the answer is not there.")

if "store" not in st.session_state:
    with st.spinner("Loading the models. The first visit after a break takes a few minutes..."):
        st.session_state.store = new_store()
        st.session_state.messages = []
store, messages = st.session_state.store, st.session_state.messages

with st.sidebar:
    st.warning("Public demo. Do not upload confidential documents.")
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader(
            f"Try your own document (up to {MAX_MB} MB)", type=["pdf", "docx", "txt", "md"]
        )
        if st.form_submit_button("Index document") and file:
            add_upload(file)
    selected = st.multiselect("Search only in (empty = all)", store.list_documents())
    st.caption(
        "This demo runs a small 1.5B model on a shared CPU, so it is slower and less accurate than "
        "the full app, which uses a 7B model on your own computer. "
        "[Code and test results](https://github.com/Aaasifff/clauserag)"
    )
    for name in SAMPLES:
        with st.expander(f"Read {name}"):
            st.text((ROOT / "evals" / name).read_text(encoding="utf-8"))

picked = None
columns = st.columns(2)
for number, example in enumerate(EXAMPLES):
    if columns[number % 2].button(example, use_container_width=True):
        picked = example

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

if question := st.chat_input("Ask about the contracts", max_chars=300) or picked:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Reading the clauses. This can take half a minute..."):
            results = store.search(question, doc_names=selected)
            stream = llm.stream_answer(question, results)
            first = next(stream, "")

        def reply_parts():
            yield first
            yield from stream

        reply = st.write_stream(reply_parts())
        show_sources(results)
    messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply, "sources": results},
    ]
