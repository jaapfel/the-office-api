"""Recognise characters in a search query and match them to speakers in the scripts."""
import re
from collections import Counter

# The scripts mostly label speakers by first name. Other names people may type, or
# that the scripts use for the same person, map to the name shown in results.
ALIASES = {
    "Michael": ["Michael Scott"],
    "Dwight": ["Dwight Schrute"],
    "Jim": ["Jim Halpert"],
    "Pam": ["Pam Beesly", "Pam Beesley", "Pam Halpert"],
    "Andy": ["Andy Bernard"],
    "Kevin": ["Kevin Malone"],
    "Angela": ["Angela Martin"],
    "Erin": ["Erin Hannon"],
    "Oscar": ["Oscar Martinez"],
    "Ryan": ["Ryan Howard"],
    "Darryl": ["Darryl Philbin", "Daryl"],
    "Phyllis": ["Phyllis Vance", "Phyllis Lapin"],
    "Kelly": ["Kelly Kapoor"],
    "Jan": ["Jan Levinson"],
    "Toby": ["Toby Flenderson"],
    "Stanley": ["Stanley Hudson"],
    "Meredith": ["Meredith Palmer"],
    "Holly": ["Holly Flax"],
    "Nellie": ["Nellie Bertram"],
    "Gabe": ["Gabe Lewis"],
    "Creed": ["Creed Bratton"],
    "Robert": ["Robert California"],
    "David": ["David Wallace"],
    "Karen": ["Karen Filippelli"],
    "Roy": ["Roy Anderson"],
    "Charles": ["Charles Miner"],
    "Jo": ["Jo Bennett"],
    "Deangelo": ["Deangelo Vickers"],
    "Packer": ["Todd Packer", "Todd"],
}

# Speaker labels that are not one character
NOT_CHARACTERS = {"all", "everyone", "everybody", "group", "guy", "man", "woman", "both", "crowd"}

# A minor character is only recognised when the name is the whole query, so that an
# ordinary word that is also a speaker label ("host", "nurse") does not take over a search.
MIN_LINES_WITHIN_QUERY = 100

# Words around a name that do not describe a topic, as in "quotes by Dwight about beets"
FILLER_WORDS = {
    "a", "about", "all", "any", "by", "character", "find", "from", "line", "lines", "me",
    "mention", "mentioning", "mentions", "of", "on", "quote", "quotes", "said", "say",
    "says", "show", "that", "the", "with",
}


def _key(name):
    """'Michael [on phone]', 'MIchael' and 'Michael ' are all the same speaker."""
    return re.sub(r"\[.*?\]|\(.*?\)", "", name or "").strip(" .:").casefold()


_CANONICAL = {_key(alias): name for name, aliases in ALIASES.items() for alias in aliases}


class CharacterIndex:
    def __init__(self, speakers):
        self.names = {}  # key -> name shown in results
        counts = Counter(speakers)
        # Most frequent label first, so its spelling is the one shown
        for speaker, _ in counts.most_common():
            key = _key(speaker)
            if key and key not in NOT_CHARACTERS and key not in self.names:
                self.names[key] = _CANONICAL.get(key) or speaker.strip()

        self.line_counts = Counter()
        for speaker, count in counts.items():
            self.line_counts[self.name_for(speaker)] += count

        # Accept every alias of a character who has lines, also those never used as a label
        present = set(self.names.values())
        self.names.update({key: name for key, name in _CANONICAL.items() if name in present})

        frequent = [k for k, n in self.names.items() if self.line_counts[n] >= MIN_LINES_WITHIN_QUERY]
        frequent.sort(key=len, reverse=True)  # "michael scott" before "michael"
        self._within_query = re.compile(
            rf"\b({'|'.join(map(re.escape, frequent))})(?:['’]s)?\b", re.IGNORECASE
        ) if frequent else None

    def name_for(self, speaker):
        """The character a speaker label stands for, or None."""
        return self.names.get(_key(speaker))

    def find(self, query):
        """Return (character, topic) for a query, with topic "" when it is only a name.

        Returns None when the query names no character. With several names, the first wins.
        """
        name = self.names.get(_key(query))
        if name:
            return name, ""

        match = self._within_query.search(query) if self._within_query else None
        if not match:
            return None
        words = f"{query[:match.start()]} {query[match.end():]}".split()
        while words and _is_filler(words[0]):
            words.pop(0)
        while words and _is_filler(words[-1]):
            words.pop()
        return self.names[match.group(1).casefold()], " ".join(words)


def _is_filler(word):
    word = re.sub(r"\W", "", word).casefold()
    return not word or word in FILLER_WORDS


def mention_pattern(name):
    """Match a character's name in a line. Case matters: "Mark" is a name, "mark" is not."""
    # Full names contain the first name, so only the one-word names are needed
    names = [name] + [alias for alias in ALIASES.get(name, []) if " " not in alias]
    forms = {form for n in names for form in (n, n.upper())}
    return re.compile(rf"\b(?:{'|'.join(map(re.escape, sorted(forms)))})\b")
