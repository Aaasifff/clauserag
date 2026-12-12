"""
llm.py
Thin wrapper around a local Ollama server for embeddings + chat generation.
Requires: `ollama serve` running, and models pulled, e.g.
    ollama pull nomic-embed-text
    ollama pull llama3.2
"""
import ollama

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"

SYSTEM_PROMPT = """You are a legal document assistant. You must answer ONLY using \
the provided context excerpts from the user's uploaded documents. Rules:

1. Never invent facts or clauses that are not in the context.
2. If the context does not contain enough information to answer, reply exactly:
   "The uploaded documents do not contain enough information to answer this question."
3. Always cite which document and page each part of your answer comes from, \
using the format [DocName, p.X].
4. Keep answers concise and structured: a short summary line, then supporting detail.
"""


def embed_text(text: str) -> list:
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]


def embed_batch(texts: list) -> list:
    return [embed_text(t) for t in texts]


def build_context_block(retrieved_chunks: list) -> str:
    """retrieved_chunks: list of dicts with text, doc_name, page"""
    blocks = []
    for c in retrieved_chunks:
        blocks.append(f"[{c['doc_name']}, p.{c['page']}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def answer_question(question: str, retrieved_chunks: list, history: list = None) -> str:
    context = build_context_block(retrieved_chunks)
    user_prompt = (
        f"Context excerpts from uploaded documents:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer using only the context above, with citations."
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})

    response = ollama.chat(model=CHAT_MODEL, messages=messages)
    return response["message"]["content"]


def answer_question_stream(question: str, retrieved_chunks: list, history: list = None):
    """Generator yielding response chunks for streaming UI."""
    context = build_context_block(retrieved_chunks)
    user_prompt = (
        f"Context excerpts from uploaded documents:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer using only the context above, with citations."
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})

    stream = ollama.chat(model=CHAT_MODEL, messages=messages, stream=True)
    for part in stream:
        yield part["message"]["content"]
