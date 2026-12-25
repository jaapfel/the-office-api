"""Run with: python -m pytest test_search.py

The embedding model is replaced with fixed vectors, so no model download is needed.
"""
import sys
from types import ModuleType

import numpy as np
import pytest

from characters import CharacterIndex

LINES = [
    ("Michael", "beets are great"),
    ("Dwight", "I grow beets"),
    ("Dwight", "Question."),
    ("Dwight [on phone]", "Question."),
    ("Jim", "paper"),
]
VECTORS = {"beets": [1, 0], "beets are great": [0.9, 0.1], "I grow beets": [1, 0.2],
           "Question.": [0, 1], "paper": [0.1, 1]}


@pytest.fixture
def engine(monkeypatch):
    model = ModuleType("sentence_transformers")
    model.SentenceTransformer = lambda name: None
    # Importing the module builds an index, so give it no rows to build from
    database = ModuleType("database")
    database.ScriptModel = type("ScriptModel", (), {"id": None})
    rows = type("Rows", (), {"query": lambda self, m: self, "order_by": lambda self, c: self,
                             "all": lambda self: [], "close": lambda self: None})
    database.SessionLocal = rows
    monkeypatch.setitem(sys.modules, "database", database)
    monkeypatch.setitem(sys.modules, "sentence_transformers", model)
    monkeypatch.delitem(sys.modules, "vector_search", raising=False)
    import vector_search

    engine = vector_search.ScriptVectorSearch()
    engine.model = type("Model", (), {"encode": lambda self, texts: np.array([VECTORS[t] for t in texts])})()
    engine.scripts_cache = [
        {"season": 1, "episode": 1, "speaker": s, "line_text": t, "viewers": 9.0} for s, t in LINES
    ]
    engine.characters = CharacterIndex(s for s, _ in LINES)
    engine.embeddings_cache = vector_search._normalize(np.array([VECTORS[t] for _, t in LINES]))
    yield engine
    sys.modules.pop("vector_search", None)


def said(found):
    return [(r["character"], r["line"]) for r in found["results"]]


def test_searches_everyone_by_default(engine):
    assert said(engine.find_lines("beets", limit=2)) == [("Michael", "beets are great"), ("Dwight", "I grow beets")]


def test_speaker_limits_results_and_repeats_are_dropped(engine):
    found = engine.find_lines("beets", speaker="Dwight")
    assert said(found) == [("Dwight", "I grow beets"), ("Dwight", "Question.")]
    assert found["total"] == 2


def test_speaker_without_text_lists_their_lines_unscored(engine):
    found = engine.find_lines(speaker="Dwight")
    assert found["total"] == 2
    assert all(r["score"] is None for r in found["results"])


def test_nothing_to_search_for(engine):
    assert engine.find_lines("  ") == {"total": 0, "results": []}
    assert engine.find_lines("beets", speaker="Nobody") == {"total": 0, "results": []}
