"""Small GGUF models run in this process by llama.cpp, for a host that has no Ollama server."""

import os
import threading
from collections.abc import Iterator
from functools import cache

# Repository, file, and the exact revision, so an upstream change cannot alter the demo.
CHAT = (
    "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "91cad51170dc346986eccefdc2dd33a9da36ead9",
)
EMBED = (
    "nomic-ai/nomic-embed-text-v1.5-GGUF",
    "nomic-embed-text-v1.5.Q8_0.gguf",
    "0188c9bf409793f810680a5a431e7b899c46104c",
)
THREADS = int(os.getenv("CLAUSERAG_THREADS", "2"))
CONTEXT_TOKENS = 6144  # five clauses of the longest allowed size, the prompt and the answer
ANSWER_TOKENS = 256

# llama.cpp contexts are not safe to share between threads, so visitors take turns.
_lock = threading.Lock()


def _model_path(variable: str, source: tuple[str, str, str]) -> str:
    """Use the file named in the environment, or download the pinned one once."""
    if path := os.getenv(variable):
        return path
    from huggingface_hub import hf_hub_download

    repo, filename, revision = source
    return hf_hub_download(repo, filename, revision=revision)


@cache
def _embedder():
    from llama_cpp import Llama

    path = _model_path("CLAUSERAG_EMBED_GGUF", EMBED)
    # An embedding model needs the whole text in one batch.
    return Llama(
        path,
        embedding=True,
        n_ctx=2048,
        n_batch=2048,
        n_ubatch=2048,
        n_threads=THREADS,
        n_threads_batch=THREADS,
        verbose=False,
    )


@cache
def _chat_model():
    from llama_cpp import Llama

    path = _model_path("CLAUSERAG_CHAT_GGUF", CHAT)
    return Llama(
        path,
        n_ctx=CONTEXT_TOKENS,
        n_threads=THREADS,
        n_threads_batch=THREADS,
        verbose=False,
    )


def embed(texts: list[str]) -> list[list[float]]:
    with _lock:
        model = _embedder()
        return [model.create_embedding(text)["data"][0]["embedding"] for text in texts]


def stream_chat(messages: list[dict]) -> Iterator[str]:
    with _lock:
        stream = _chat_model().create_chat_completion(
            messages, stream=True, temperature=0, max_tokens=ANSWER_TOKENS
        )
        for part in stream:
            yield part["choices"][0]["delta"].get("content") or ""
