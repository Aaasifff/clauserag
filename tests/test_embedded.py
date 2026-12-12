import pytest

from app import embedded, llm

RESULT = {"doc_name": "a.txt", "page": 1, "text": "AED 100", "score": 1.0}
MESSAGES = llm.build_messages("What is the fee?", [RESULT])


@pytest.fixture
def replies(monkeypatch):
    """Stand in for the models: the first reply is the answer, the second is the check."""
    queue = []
    monkeypatch.setattr(embedded, "_chat_model", lambda: None)
    monkeypatch.setattr(embedded, "_checker", lambda: None)
    monkeypatch.setattr(embedded, "_complete", lambda model, messages, limit: queue.pop(0))
    return queue


def test_a_checked_answer_is_returned(replies):
    replies += ["The fee is AED 100. [a.txt, p.1]", "Yes"]
    assert embedded.answer("What is the fee?", MESSAGES) == "The fee is AED 100. [a.txt, p.1]"


def test_an_answer_about_something_else_becomes_a_refusal(replies):
    replies += ["Parking is free. [a.txt, p.1]", "No"]
    assert embedded.answer("What is the fee?", MESSAGES) == llm.REFUSAL


def test_a_refusal_in_other_words_is_made_exact(replies):
    replies += ["The fee is not mentioned in the excerpts."]
    assert embedded.answer("What is the fee?", MESSAGES) == llm.REFUSAL


def test_the_check_does_not_see_citations():
    last = embedded.check_messages("What is the fee?", "AED 100. [a.txt, p.1]")[-1]
    assert "AED 100.\n" in last["content"] and "a.txt" not in last["content"]


def test_the_examples_come_before_the_question():
    messages = embedded.answer_messages(MESSAGES)
    assert messages[0]["role"] == "system"
    assert "What is the fee?" in messages[-1]["content"]
    assert "van_hire" not in messages[-1]["content"]
