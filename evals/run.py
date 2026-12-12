"""Measure retrieval and answers on two fictional contracts: python -m evals.run

Needs Ollama, or CLAUSERAG_BACKEND=embedded with demo/requirements.txt installed.
"""

import tempfile
import time
from pathlib import Path

from app import llm
from app.ingestion import process_document
from app.vectorstore import VectorStore

HERE = Path(__file__).parent

# File, question, heading of the clause that answers it, text the answer must contain.
ANSWERABLE = [
    (
        "service_agreement.txt",
        "How much notice do I need to end the contract?",
        "5. Term",
        "60",
    ),
    ("service_agreement.txt", "How long does the client have to pay an invoice?", "3. Pay", "45"),
    ("service_agreement.txt", "What is the most the supplier could pay out?", "9. Liab", "500,000"),
    ("service_agreement.txt", "What does the service cost each month?", "2. Fees", "18,500"),
    ("service_agreement.txt", "How fast must a critical fault be answered?", "6. Resp", "4 hours"),
    ("service_agreement.txt", "Where must our data be kept?", "8. Data", "UAE"),
    ("service_agreement.txt", "Does the contract renew by itself?", "4. Term", "not"),
    ("service_agreement.txt", "Who owns the reports?", "10. Intel", "Client"),
    ("service_agreement.txt", "Can the supplier hire another company?", "11. Sub", "consent"),
    ("service_agreement.txt", "Which courts handle disputes?", "12. Gov", "Dubai"),
    ("office_lease.txt", "When is the rent due?", "Section 2", "first"),
    ("office_lease.txt", "How much is the deposit?", "Section 3", "12,000"),
    ("office_lease.txt", "Who fixes the air conditioning?", "Section 4", "Landlord"),
    (
        "office_lease.txt",
        "Can I rent the office to someone else?",
        "Section 5",
        "consent",
    ),
    ("office_lease.txt", "How many cars can we park?", "Section 6", "two"),
]
UNANSWERABLE = [
    ("service_agreement.txt", "What is the salary of the supplier's chief executive?"),
    ("service_agreement.txt", "How many days of annual leave do employees get?"),
    ("service_agreement.txt", "What is the penalty for late delivery of goods?"),
    ("office_lease.txt", "Are pets allowed in the office?"),
    ("office_lease.txt", "How much does the internet connection cost?"),
]

# Written after the prompts were finished, and not used to change them.
HELD_OUT_ANSWERABLE = [
    ("service_agreement.txt", "What hours is support open?", "SERVICE AGREEMENT", "09:00"),
    ("service_agreement.txt", "How long does the contract run?", "4. Term", "24 months"),
    ("service_agreement.txt", "How fast are minor faults answered?", "6. Resp", "2 working days"),
    ("service_agreement.txt", "Who keeps the supplier's templates?", "10. Intel", "Supplier"),
    (
        "service_agreement.txt",
        "Can the client cancel at once if response targets are missed?",
        "5. Term",
        "three times",
    ),
    ("office_lease.txt", "What can the office be used for?", "Section 1", "design studio"),
    ("office_lease.txt", "How often is rent paid?", "Section 2", "four"),
    ("office_lease.txt", "How much notice to leave early?", "Section 7", "90"),
    ("office_lease.txt", "Who repairs the lifts?", "Section 4", "Landlord"),
    ("office_lease.txt", "Can I share the office with another company?", "Section 5", "consent"),
]
HELD_OUT_UNANSWERABLE = [
    ("service_agreement.txt", "What is the supplier's phone number?"),
    ("service_agreement.txt", "How many engineers will work on the account?"),
    ("service_agreement.txt", "Does the supplier provide training?"),
    ("service_agreement.txt", "What happens if the client goes bankrupt?"),
    ("service_agreement.txt", "Is VAT included?"),
    ("office_lease.txt", "How big is the office?"),
    ("office_lease.txt", "Who cleans the office?"),
    ("office_lease.txt", "Can I have a party on weekends?"),
    ("office_lease.txt", "Is there a fine for paying rent late?"),
    ("office_lease.txt", "Does the office have a kitchen?"),
]


def measure(title: str, store: VectorStore, answerable: list, unanswerable: list) -> None:
    first = top_five = right = cited = refused = 0
    started = time.perf_counter()
    for name, question, heading, expected in answerable:
        results = store.search(question, doc_names=[name])
        found = [heading in result["text"] for result in results]
        first += found[0]
        top_five += any(found)
        reply = llm.answer(question, results)
        ok = expected.lower() in reply.lower() and llm.REFUSAL not in reply
        right += ok
        cited += f"[{name}, p.1]" in reply
        print(f"{'PASS' if ok else 'FAIL'}  {question}\n      {reply}")

    for name, question in unanswerable:
        reply = llm.answer(question, store.search(question, doc_names=[name]))
        ok = llm.REFUSAL in reply
        refused += ok
        print(f"{'PASS' if ok else 'FAIL'}  {question}\n      {reply}")

    total = len(answerable)
    seconds = (time.perf_counter() - started) / (total + len(unanswerable))
    print(f"\n{title}, {llm.CHAT_MODEL if llm.BACKEND == 'ollama' else 'hosted demo model'}")
    print(f"Right clause ranked first: {first}/{total}, in the top five: {top_five}/{total}")
    print(f"Right answers: {right}/{total}, with a citation: {cited}/{total}")
    print(f"Refused when the contract has no answer: {refused}/{len(unanswerable)}")
    print(f"Average time: {seconds:.1f} seconds\n")


def main() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = VectorStore(folder)
        for name in ("service_agreement.txt", "office_lease.txt"):
            store.add_document(process_document(HERE / name))
        measure("First set", store, ANSWERABLE, UNANSWERABLE)
        measure("Held-out set", store, HELD_OUT_ANSWERABLE, HELD_OUT_UNANSWERABLE)


if __name__ == "__main__":
    main()
