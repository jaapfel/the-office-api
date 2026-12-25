"""Run with: python -m pytest test_characters.py"""
import pytest

from characters import CharacterIndex

SPEAKERS = (
    ["Michael"] * 200 + ["Michael ", "MIchael", "Michael [on phone]"]
    + ["Darryl"] * 100 + ["Daryl"] * 5
    + ["David"] * 90 + ["David Wallace"] * 20
    + ["Todd Packer"] * 60 + ["Packer"] * 50
    + ["Nurse"] * 20 + ["Mose"] * 20 + ["All"] * 150 + ["Pam's Mom", None]
)


@pytest.fixture(scope="module")
def index():
    return CharacterIndex(SPEAKERS)


def test_labels_for_the_same_person_are_combined(index):
    assert index.name_for("Michael [on phone]") == "Michael"
    assert index.name_for("Daryl") == "Darryl"
    assert index.line_counts["Michael"] == 203
    assert index.name_for("Pam's Mom") == "Pam's Mom"
    assert index.name_for("All") is None


def test_listed_characters_have_enough_lines_most_first(index):
    assert [c["name"] for c in index.listed()] == ["Michael", "David", "Packer", "Darryl"]
    assert index.listed()[0] == {"name": "Michael", "lines": 203}


def test_no_speakers():
    assert CharacterIndex([]).listed() == []
