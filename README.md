# ClauseRAG

Ask plain-English questions about contracts and get short answers that cite the document and page. The full app runs on your own computer with [Ollama](https://ollama.com), so confidential files are never sent to a cloud service.

**[Try the live demo](https://clauserag.streamlit.app/)** (two sample contracts, no sign-up)

![CI](https://github.com/Aaasifff/clauserag/actions/workflows/ci.yml/badge.svg)

![ClauseRAG answering with a citation, then refusing](docs/demo.gif)

## What it does

- Reads PDF (PyMuPDF), Word (python-docx, including tables), TXT and Markdown files
- Splits the text at clause headings such as `5. Termination`, `Section 4 Repairs` or `GOVERNING LAW`
- Stores each clause in ChromaDB with a `nomic-embed-text` embedding
- Ranks clauses with a hybrid score: 75% cosine similarity and 25% BM25 keyword match
- Tells a local model to answer only from the top five clauses, cite `[document, p.N]`, and refuse when the answer is not there
- Shows the source clauses and their scores under every answer
- Offers the same search and answers over HTTP with FastAPI

## Run it

You need Python 3.11 or newer and Ollama.

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Add a document in the sidebar, press **Index documents**, then ask a question. For a smaller model, pull `llama3.2` and set `CLAUSERAG_CHAT_MODEL=llama3.2`.

The index is kept in `data/`, which is not committed. Uploaded files are deleted as soon as their text has been read.

## HTTP API

```bash
uvicorn app.api:app
curl -F "file=@evals/office_lease.txt" localhost:8000/documents
curl -H "Content-Type: application/json" -d '{"question": "How much is the deposit?"}' localhost:8000/ask
```

`/ask` returns the answer and its source clauses. Interactive docs are at `/docs`. The API has no login, so keep it on your own computer or put one in front of it.

## Hosted demo

[clauserag.streamlit.app](https://clauserag.streamlit.app/) runs the code in `demo/`, a version for a free host with no Ollama and no API key. It goes to sleep when nobody uses it. Press the button to wake it, then give it a minute or two. It runs Qwen2.5 1.5B and `nomic-embed-text` inside the app with llama.cpp, using about 2 GB of memory and 2 CPU cores. Each visitor gets a separate temporary index. Do not upload confidential documents to it.

A model this small tends to answer with the nearest clause when the contract says nothing. Two things reduce that: worked examples in the prompt, and a second short prompt that checks whether the reply is about the question. If it is not, the app refuses instead.

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest                 # no Ollama or model needed
python -m evals.run    # 40 questions about two fictional contracts, needs Ollama
```

Results on 12 December 2026. The first 20 questions were used while building the app. The other 20 were written after the prompts were finished and were not used to change them.

| Model | Questions | Right answers | Answers with a correct citation | Refused when there was no answer |
|---|---|---|---|---|
| `qwen2.5:7b` (default) | first 20 | 15/15 | 15/15 | 5/5 |
| `qwen2.5:7b` (default) | other 20 | 10/10 | 10/10 | 8/10 |
| Hosted demo, 1.5B with the check | first 20 | 15/15 | 15/15 | 4/5 |
| Hosted demo, 1.5B with the check | other 20 | 10/10 | 7/10 | 7/10 |
| `llama3.2` | first 20 | 15/15 | 12/15 | 4/5 |

Without the examples and the check, the 1.5B model got 14/15 right on the first set, cited 6/15 and refused 1/5.

Search put the right clause in the top five for all 25 questions that have an answer, and first for 22. A pass means the reply contains the expected fact. This is a small test on short, tidy contracts written for this project. It catches regressions but does not prove accuracy on real ones.

## What changed from the first version

The first version gave wrong answers even when the answer was in the document. Chroma measures squared L2 distance by default, but the code treated it as cosine distance. Scores came out around -300, so the keyword part of the blend had no effect. The fixes were:

- cosine distance, with a test that fails under L2
- real BM25 scores scaled to 0-1, so the 75/25 weights mean something
- the `search_query:` and `search_document:` prefixes that `nomic-embed-text` was trained with
- one clause per chunk instead of packing several clauses together
- a larger context window, because Ollama silently cuts off text that does not fit

## Limits

- Scanned PDFs need OCR first. The app says so instead of indexing an empty file.
- Word files have no fixed pages, so their citations always say page 1.
- Headings in an unusual style are not recognised, and that text is split by length instead.
- Every search scores every clause. That is fine for one person's documents, not for a large archive.
- It can be wrong. Check the source clause. It is not legal advice.
