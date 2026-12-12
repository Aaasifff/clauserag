"""Small GGUF models run in this process by llama.cpp, for a host that has no Ollama server.

A 1.5B model follows worked examples better than rules, and it tends to answer with the nearest
clause when the contract says nothing. So it sees examples first, and a second short prompt
checks that its reply is about the question. If not, the reply is replaced by the refusal.
"""

import os
import re
import threading
from functools import cache

from .llm import REFUSAL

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
CONTEXT_TOKENS = 6144  # the examples, five clauses of the longest allowed size and the answer
ANSWER_TOKENS = 256

REMINDER = f"\n\nIf the excerpts do not mention this, reply with exactly: {REFUSAL}"
EXAMPLE_EXCERPTS = """Excerpts:

[van_hire.txt, p.2]
4. Fuel
The Hirer returns the van with a full tank. A refuelling charge of AED 150 applies otherwise.

[van_hire.txt, p.3]
7. Drivers
Only the Hirer may drive the van. Drivers must be over 25.

Question: """
ANSWER_EXAMPLES = [
    (
        "What happens if I bring the van back empty?",
        "You pay a refuelling charge of AED 150. [van_hire.txt, p.2]",
    ),
    ("Is there a child seat in the van?", REFUSAL),
    (
        "Can my brother drive the van?",
        "No, only the Hirer may drive the van. [van_hire.txt, p.3]",
    ),
    ("What does the insurance cost?", REFUSAL),
    ("What colour is the van?", REFUSAL),
    ("How old must a driver be?", "Drivers must be over 25. [van_hire.txt, p.3]"),
    ("Is there a fine for smoking in the van?", REFUSAL),
]

CHECK_PROMPT = (
    "You check answers. Reply Yes if the reply gives the information the question asks for. "
    "Reply No if the reply is about something else."
)
CHECK_EXAMPLES = [
    (
        "What happens if I bring the van back empty?",
        "You pay a refuelling charge of AED 150.",
        "Yes",
    ),
    ("Is there a child seat in the van?", "Only the Hirer may drive the van.", "No"),
    ("Can my brother drive the van?", "Only the Hirer may drive the van.", "Yes"),
    ("What does the insurance cost?", "A refuelling charge of AED 150 applies.", "No"),
    ("Who repairs the van?", "The Owner maintains the engine and tyres.", "Yes"),
    ("Who cleans the van?", "The Owner maintains the engine and tyres.", "No"),
    (
        "Is there a fine for returning the van late?",
        "A refuelling charge of AED 150 applies.",
        "No",
    ),
    ("Can I take the van abroad?", "The Hirer must ask before leaving the country.", "Yes"),
]
# The model often refuses in its own words. The app promises one fixed sentence.
REFUSED = re.compile(
    r"(excerpts?|documents?) (do|does) not|not (mentioned|specified|stated|provided)", re.IGNORECASE
)

# llama.cpp contexts are not safe to share between threads, so visitors take turns.
_lock = threading.Lock()


def _model_path(variable: str, source: tuple[str, str, str]) -> str:
    """Use the file named in the environment, or download the pinned one once."""
    if path := os.getenv(variable):
        return path
    from huggingface_hub import hf_hub_download

    repo, filename, revision = source
    return hf_hub_download(repo, filename, revision=revision)


def _load(variable: str, source: tuple[str, str, str], **options):
    from llama_cpp import Llama

    return Llama(
        _model_path(variable, source),
        n_threads=THREADS,
        n_threads_batch=THREADS,
        verbose=False,
        **options,
    )


@cache
def _embedder():
    # An embedding model needs the whole text in one batch.
    return _load(
        "CLAUSERAG_EMBED_GGUF", EMBED, embedding=True, n_ctx=2048, n_batch=2048, n_ubatch=2048
    )


@cache
def _chat_model():
    return _load("CLAUSERAG_CHAT_GGUF", CHAT, n_ctx=CONTEXT_TOKENS)


@cache
def _checker():
    # The same file is mapped twice, so this costs little memory. With its own context, each
    # prompt keeps its examples cached and only the new part has to be read.
    return _load("CLAUSERAG_CHAT_GGUF", CHAT, n_ctx=1536)


def load() -> None:
    """Load the models before the first question, so that nobody waits for a download."""
    with _lock:
        _embedder()
        _chat_model()
        _checker()


def embed(texts: list[str]) -> list[list[float]]:
    with _lock:
        model = _embedder()
        return [model.create_embedding(text)["data"][0]["embedding"] for text in texts]


def _complete(model, messages: list[dict], max_tokens: int) -> str:
    reply = model.create_chat_completion(messages, temperature=0, max_tokens=max_tokens)
    return (reply["choices"][0]["message"]["content"] or "").strip()


def answer_messages(messages: list[dict]) -> list[dict]:
    """Put the worked examples between the system prompt and the question."""
    system, question = messages
    examples = []
    for asked, reply in ANSWER_EXAMPLES:
        examples += [
            {"role": "user", "content": EXAMPLE_EXCERPTS + asked + REMINDER},
            {"role": "assistant", "content": reply},
        ]
    return [system, *examples, {"role": "user", "content": question["content"] + REMINDER}]


def check_messages(question: str, reply: str) -> list[dict]:
    def ask(question: str, reply: str) -> dict:
        text = f"Question: {question}\nReply: {reply}\n\nDoes the reply answer the question?"
        return {"role": "user", "content": f"{text} Yes or No."}

    examples = []
    for asked, given, verdict in CHECK_EXAMPLES:
        examples += [ask(asked, given), {"role": "assistant", "content": verdict}]
    without_citations = re.sub(r"\s*\[[^\]]*\]", "", reply)
    return [
        {"role": "system", "content": CHECK_PROMPT},
        *examples,
        ask(question, without_citations),
    ]


def answer(question: str, messages: list[dict]) -> str:
    with _lock:
        reply = _complete(_chat_model(), answer_messages(messages), ANSWER_TOKENS)
        if not reply or REFUSED.search(reply):
            return REFUSAL
        verdict = _complete(_checker(), check_messages(question, reply), 1)
    return reply if verdict.startswith("Yes") else REFUSAL
