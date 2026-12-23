"""Run with: python -m pytest test_characters.py"""
import pytest

from characters import CharacterIndex, mention_pattern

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


@pytest.mark.parametrize("query, expected", [
    ("michael", ("Michael", "")),
    (" Michael Scott ", ("Michael", "")),
    ("quotes by Michael", ("Michael", "")),
    ("Michael's quotes about paper", ("Michael", "paper")),
    ("daryl", ("Darryl", "")),
    ("david wallace", ("David", "")),
    ("todd", ("Packer", "")),
    ("mose", ("Mose", "")),
    ("pam's mom", ("Pam's Mom", "")),
    ("darryl and michael in the warehouse", ("Darryl", "and michael in the warehouse")),
    ("fire safety panic", None),
    ("nurse at the hospital", None),
    ("all", None),
    ("all the beets", None),
    ("michaelangelo", None),
    ("", None),
])
def test_find(index, query, expected):
    assert index.find(query) == expected


def test_labels_for_the_same_person_are_combined(index):
    assert index.name_for("Michael [on phone]") == "Michael"
    assert index.line_counts["Michael"] == 203
    assert index.name_for("Pam's Mom") == "Pam's Mom"
    assert index.name_for("All") is None


def test_no_speakers():
    assert CharacterIndex([]).find("michael") is None


def test_mentions():
    assert mention_pattern("Darryl").search("Where is Daryl?")
    assert mention_pattern("Michael").search("MICHAEL! Michael's here")
    assert not mention_pattern("Mark").search("On your mark")
    assert not mention_pattern("Jan").search("See you in January")
