"""Apply viewership.csv to scripts.csv and the_office.db. Run with: python update_viewership.py

viewership.csv holds one row per episode, from the Wikipedia season pages
(https://en.wikipedia.org/wiki/List_of_The_Office_(American_TV_series)_episodes).
Episodes are numbered as in the scripts, where an hour-long episode is one episode,
so later numbers in a season can be lower than the ones Wikipedia shows.
"""
import csv
import os
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))


def load_episodes(path=os.path.join(HERE, "viewership.csv")):
    """Return {(season, episode): {"title", "viewers_millions"}}."""
    with open(path, newline="", encoding="utf-8") as f:
        return {
            (int(row["season"]), int(row["episode"])): {
                "title": row["title"],
                "viewers_millions": float(row["us_viewers_millions"]),
            }
            for row in csv.DictReader(f)
        }


def update_scripts_csv(path, viewers):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    episodes = {(int(r["season"]), int(r["episode"])) for r in rows}
    if episodes != set(viewers):
        raise SystemExit(f"Episodes differ between the files: {sorted(episodes ^ set(viewers))}")

    for row in rows:
        row["us_viewers_millions"] = viewers[int(row["season"]), int(row["episode"])]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def update_database(path, viewers):
    connection = sqlite3.connect(path)
    with connection:
        connection.executemany(
            "UPDATE scripts SET us_viewers_millions = ? WHERE season = ? AND episode = ?",
            [(value, season, episode) for (season, episode), value in viewers.items()],
        )
    connection.close()


if __name__ == "__main__":
    viewers = {key: info["viewers_millions"] for key, info in load_episodes().items()}
    update_scripts_csv(os.path.join(HERE, "scripts.csv"), viewers)
    update_database(os.path.join(HERE, "the_office.db"), viewers)
    print(f"Updated viewership for {len(viewers)} episodes")
