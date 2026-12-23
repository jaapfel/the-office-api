"""Run with: python -m pytest test_chat.py

The Gemini client and the search index are replaced, so no API key or model download is needed.
"""
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("GEMINI_API_KEY", "test-key")


class FakeSearch:
    def __init__(self):
        self.queries = []

    def search(self, query, top_k=4):
        self.queries.append(query)
        return [
            {
                "episode": "S2E12",
                "character": "Michael",
                "line": text,
                "viewers_millions": 9.5,
                "score": 80.0,
            }
            for text in ("Michael.", "I burned my foot today.")
        ]


@pytest.fixture
def chat(monkeypatch):
    fake_module = ModuleType("vector_search")
    fake_module.search_engine = FakeSearch()
    monkeypatch.setitem(sys.modules, "vector_search", fake_module)
    monkeypatch.delitem(sys.modules, "main", raising=False)
    import main

    calls = []
    reply = SimpleNamespace(text="An answer")

    def generate_content(**kwargs):
        calls.append(kwargs)
        return reply

    monkeypatch.setattr(
        main, "client", SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    )
    http = TestClient(main.app)

    def send(message, **body):
        response = http.post("/api/chat", json={"message": message, **body})
        assert response.status_code == 200
        return response.json()

    yield SimpleNamespace(send=send, calls=calls, reply=reply, main=main, search=fake_module.search_engine)
    sys.modules.pop("main", None)


def sent(call):
    return [(c.role, c.parts[0].text) for c in call["contents"]]


def test_question_is_sent_with_script_lines(chat):
    assert chat.send("What did Michael burn?") == {"response": "An answer"}
    [(role, text)] = sent(chat.calls[0])
    assert role == "user"
    assert "[S2E12, 9.5M viewers] Michael: I burned my foot today." in text
    assert "Michael: Michael." not in text
    assert "User Question: What did Michael burn?" in text


def test_follow_up_uses_history_as_the_dashboard_sends_it(chat):
    chat.send("And Dwight?", history=[
        {"role": "user", "text": "What did Michael burn?"},
        {"role": "assistant", "text": "His foot."},
        {"role": "user", "text": "And Dwight?"},
    ])
    messages = sent(chat.calls[0])
    assert messages[:2] == [("user", "What did Michael burn?"), ("model", "His foot.")]
    assert len(messages) == 3
    assert messages[2][1].count("And Dwight?") == 1
    assert messages[2][1].count("I burned my foot today.") == 1
    assert chat.search.queries == ["And Dwight?", "What did Michael burn? And Dwight?"]


def test_long_or_malformed_history(chat):
    long_history = [
        {"role": role, "text": f"{role} {i}"} for i in range(20) for role in ("user", "assistant")
    ]
    chat.send("Next", history=long_history + [{"role": "assistant", "text": []}, "junk"])
    messages = sent(chat.calls[0])
    assert len(messages) == 11
    assert messages[0] == ("user", "user 15")

    chat.send("Next", history=None)
    assert len(sent(chat.calls[1])) == 1


def test_empty_message_does_not_call_the_model(chat):
    assert "Please ask a question" in chat.send("")["response"]
    assert chat.calls == []


def test_off_topic_question_gets_the_default_response(chat):
    chat.reply.text = "OFF_TOPIC\n"
    assert chat.send("What is the capital of France?") == {
        "response": chat.main.CHAT_OFF_TOPIC_RESPONSE
    }
    assert "reply with exactly OFF_TOPIC" in chat.calls[0]["config"].system_instruction
