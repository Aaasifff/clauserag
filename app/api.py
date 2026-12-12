"""HTTP API over the same search and answers: uvicorn app.api:app"""

import tempfile
from functools import cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import llm
from .ingestion import UnreadableDocument, process_document
from .vectorstore import VectorStore

MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="ClauseRAG", description="Ask questions about contracts, with citations.")


@cache
def get_store() -> VectorStore:
    return VectorStore()


Store = Annotated[VectorStore, Depends(get_store)]


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    documents: list[str] = []  # empty means all


class Source(BaseModel):
    doc_name: str
    page: int
    score: float
    text: str


class Answer(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/documents")
def list_documents(store: Store) -> list[str]:
    return store.list_documents()


@app.post("/documents", status_code=201)
def add_document(file: UploadFile, store: Store) -> dict[str, str | int]:
    # Keep only the last part of the name, so it cannot point outside the temporary folder.
    name = Path((file.filename or "").replace("\\", "/")).name
    if not name:
        raise HTTPException(422, "The file needs a name.")
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB.")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        path.write_bytes(content)
        try:
            chunks = process_document(path)
        except UnreadableDocument as error:
            raise HTTPException(422, str(error)) from error
    store.add_document(chunks)
    return {"document": name, "clauses": len(chunks)}


@app.post("/ask")
def ask(body: Question, store: Store) -> Answer:
    results = store.search(body.question, doc_names=body.documents)
    if not results:
        raise HTTPException(404, "No matching document is indexed.")
    return Answer(answer=llm.answer(body.question, results), sources=results)
