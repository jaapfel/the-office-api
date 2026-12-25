"""Run with: python -m pytest test_analysis.py

Uses the committed database. Gemini and the search index are replaced.
"""
import json
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("GEMINI_API_KEY", "test-key")

ANSWER = {"main_characters": ["Michael", "Dwight"], "sentiment": "Chaotic", "summary": "A fire drill."}


@pytest.fixture
def api(monkeypatch):
    fake_module = ModuleType("vector_search")
    fake_module.search_engine = None
    monkeypatch.setitem(sys.modules, "vector_search", fake_module)
    monkeypatch.delitem(sys.modules, "main", raising=False)
    import main

    prompts = []
    reply = SimpleNamespace(text=json.dumps(ANSWER))

    def generate_content(model, contents, **kwargs):
        prompts.append(contents)
        return reply

    monkeypatch.setattr(main.client.models, "generate_content", generate_content)
    return SimpleNamespace(client=TestClient(main.app), prompts=prompts, reply=reply)


def analyze(api, season=5, episode=13):
    return api.client.post("/api/analyze", json={"season": season, "episode_number": episode})


def test_sends_the_whole_episode(api):
    response = analyze(api)

    assert response.status_code == 200
    assert response.json() == {**ANSWER, "main_characters": "Michael, Dwight", "lines_analyzed": 416, "unusual": {
        "direction": "above", "percent": 172, "viewers_millions": 22.91, "typical_millions": 8.41, "reason": None
    }}
    # The last line of the episode reaches the model, not only the first 120
    assert "you can throw away those" in api.prompts[0]


def test_unknown_episode_is_not_found(api):
    response = analyze(api, season=1, episode=20)

    assert response.status_code == 404
    assert api.prompts == []


@pytest.mark.parametrize("text", ["not json", "[]", '{"summary": "only this"}', None])
def test_bad_model_answer_is_an_error(api, text):
    api.reply.text = text

    response = analyze(api)

    assert response.status_code == 502
    assert "summary" not in response.json()


def test_overview_averages_episodes_not_lines(api):
    seasons = api.client.get("/api/overview").json()["chart_data"]

    # Season 1: (11.23 + 5.95 + 5.83 + 5.26 + 5.03 + 4.83) / 6
    assert seasons[0] == {"season": "S1", "viewership": 6.36}


def test_episode_facts(api):
    body = api.client.get("/api/episodes/5/13").json()

    assert body["title"] == "Stress Relief"
    assert (body["viewers_millions"], body["season_rank"], body["total_lines"]) == (22.91, 1, 416)
    assert body["top_speakers"][0]["name"] == "Michael"
    assert len(body["season_titles"]) == 26


def test_unknown_episode_has_no_facts(api):
    assert api.client.get("/api/episodes/1/20").status_code == 404
