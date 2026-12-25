"""Match the speaker labels in the scripts to characters."""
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

# Characters with fewer lines than this are left out of the character filter
MIN_LINES_TO_LIST = 100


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

    def name_for(self, speaker):
        """The character a speaker label stands for, or None."""
        return self.names.get(_key(speaker))

    def listed(self):
        """The characters to offer as a filter, the most talkative first."""
        return [
            {"name": name, "lines": lines}
            for name, lines in self.line_counts.most_common()
            if name is not None and lines >= MIN_LINES_TO_LIST
        ]
