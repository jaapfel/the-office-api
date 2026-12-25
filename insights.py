"""Facts behind the dashboard's AI features. Everything here is computed from the data."""
from collections import Counter, defaultdict
from statistics import median

from characters import CharacterIndex

# An episode is unusual when its audience is this far from its season's typical one
UNUSUAL_SHARE = 0.2
MOVERS_SHOWN = 5
MIN_SHARE_CHANGE = 1.0  # percentage points
# Fewer lines than this in an episode is a cameo
MIN_EPISODE_LINES = 10


def _episode(episodes, season, episode):
    info = episodes[season, episode]
    return {
        "season": season,
        "episode": episode,
        "title": info["title"],
        "viewers_millions": info["viewers_millions"],
    }


def _season_episodes(episodes, season):
    return [_episode(episodes, s, e) for s, e in sorted(episodes) if s == season]


def unusual_episode(episodes, season, episode):
    """How an episode's audience differs from a typical one that season, or None."""
    typical = median(e["viewers_millions"] for e in _season_episodes(episodes, season))
    viewers = episodes[season, episode]["viewers_millions"]
    difference = viewers / typical - 1
    if abs(difference) < UNUSUAL_SHARE:
        return None
    return {
        "direction": "above" if difference > 0 else "below",
        "percent": round(abs(difference) * 100),
        "viewers_millions": viewers,
        "typical_millions": round(typical, 2),
    }


class LineCounts:
    """Lines per character, by season and by episode."""

    def __init__(self, rows):
        """rows: (season, episode, speaker) for every script line."""
        index = CharacterIndex(speaker for _, _, speaker in rows)
        self.season_totals = Counter()
        self.by_season = defaultdict(Counter)
        self.by_episode = defaultdict(Counter)
        for season, episode, speaker in rows:
            self.season_totals[season] += 1
            name = index.name_for(speaker)
            if name is not None:
                self.by_season[season][name] += 1
                self.by_episode[name][season, episode] += 1

    def share(self, name, season):
        return 100 * self.by_season[season][name] / self.season_totals[season]


def _average(season_episodes):
    return sum(e["viewers_millions"] for e in season_episodes) / len(season_episodes)


def biggest_drop_season(episodes):
    seasons = sorted({season for season, _ in episodes})
    averages = {s: _average(_season_episodes(episodes, s)) for s in seasons}
    return min(seasons[1:], key=lambda s: averages[s] - averages[s - 1])


def season_change(episodes, counts, season):
    """What changed between the season before and this one."""
    now, before = _season_episodes(episodes, season), _season_episodes(episodes, season - 1)
    average, previous = _average(now), _average(before)

    names = set(counts.by_season[season]) | set(counts.by_season[season - 1])
    shares = {n: (counts.share(n, season - 1), counts.share(n, season)) for n in names}
    movers = []
    for name in sorted(names, key=lambda n: (-abs(shares[n][1] - shares[n][0]), n)):
        old, new = shares[name]
        if abs(new - old) < MIN_SHARE_CHANGE or len(movers) == MOVERS_SHOWN:
            break
        per_episode = counts.by_episode[name]
        if new > old:
            # Their biggest episode of this season
            key = max((k for k in per_episode if k[0] == season), key=per_episode.get)
            why = "their most lines this season"
        elif new < MIN_SHARE_CHANGE:
            # They left: the last episode of the two seasons where they had a real part
            keys = [k for k, n in per_episode.items()
                    if k[0] in (season - 1, season) and n >= MIN_EPISODE_LINES]
            if not keys:
                continue
            key = max(keys)
            why = "their last sizeable part in these two seasons"
        else:
            key = max((k for k in per_episode if k[0] == season - 1), key=per_episode.get)
            why = "their most lines the season before"
        movers.append({
            "name": name,
            "previous_share": round(old, 1),
            "share": round(new, 1),
            "episode": {**_episode(episodes, *key), "note": why},
        })

    facts = {
        "season": season,
        "average_millions": round(average, 2),
        "previous_average_millions": round(previous, 2),
        "change_percent": round(100 * (average / previous - 1), 1),
        # Whether the audience was already moving before this season
        "earlier_change_percent": None,
        "highest": max(now, key=lambda e: e["viewers_millions"]),
        "lowest": min(now, key=lambda e: e["viewers_millions"]),
        "premiere": now[0],
        "finale": now[-1],
        "movers": movers,
    }
    if (season - 2, 1) in episodes:
        earlier = _average(_season_episodes(episodes, season - 2))
        facts["earlier_change_percent"] = round(100 * (previous / earlier - 1), 1)
    return facts


def cited_episodes(facts):
    """{(season, episode): title} for every episode the facts mention."""
    mentioned = [facts[k] for k in ("highest", "lowest", "premiere", "finale")]
    mentioned += [m["episode"] for m in facts["movers"]]
    return {(e["season"], e["episode"]): e["title"] for e in mentioned}
