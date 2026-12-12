"""Build the movies database from the IMDb data files (films with at least 10,000 votes).

Usage: python src/build_movies.py data/raw/imdb data/db/movies.db
"""
import json
import pathlib
import sqlite3
import sys

import pandas as pd

MIN_VOTES = 10000
CAST_ROLES = {"actor", "actress"}
OTHER_ROLES = {"producer", "composer", "cinematographer", "editor"}
READ = dict(sep="\t", na_values="\\N", quoting=3, dtype=str)  # IMDb files are tab-separated, \N = missing

DDL = """
CREATE TABLE movies (             -- one row per feature film with at least 10,000 IMDb user ratings
  movie_id TEXT PRIMARY KEY,      -- IMDb id, e.g. 'tt0111161'
  title TEXT NOT NULL,            -- e.g. 'The Shawshank Redemption'
  original_title TEXT NOT NULL,   -- title in the original language, e.g. 'Le fabuleux destin d''Amélie Poulain'
  release_year INTEGER,           -- e.g. 1994
  runtime_minutes INTEGER,
  avg_rating REAL NOT NULL,       -- average IMDb user rating, 1.0 to 10.0
  num_votes INTEGER NOT NULL      -- number of IMDb user ratings (snapshot taken 2026-12-07)
);
CREATE TABLE genres (
  genre_id INTEGER PRIMARY KEY,
  genre_name TEXT NOT NULL        -- e.g. 'Drama', 'Sci-Fi', 'Animation'
);
CREATE TABLE movie_genres (       -- links movies to genres; each movie has 1 to 3 genres
  movie_id TEXT NOT NULL REFERENCES movies(movie_id),
  genre_id INTEGER NOT NULL REFERENCES genres(genre_id),
  PRIMARY KEY (movie_id, genre_id)
);
CREATE TABLE people (
  person_id TEXT PRIMARY KEY,     -- IMDb id, e.g. 'nm0000209'
  name TEXT NOT NULL,             -- e.g. 'Tim Robbins'
  birth_year INTEGER,             -- NULL if unknown
  death_year INTEGER              -- NULL if still alive or unknown
);
CREATE TABLE credits (            -- who worked on which movie, and in what role; one row per person per role per movie
  movie_id TEXT NOT NULL REFERENCES movies(movie_id),
  person_id TEXT NOT NULL REFERENCES people(person_id),
  role TEXT NOT NULL,             -- 'actor', 'actress', 'director', 'writer', 'producer', 'composer', 'cinematographer' or 'editor'
  cast_order INTEGER,             -- billing position among the main cast (1 = listed first); NULL for roles other than actor/actress
  character_name TEXT,            -- character played, e.g. 'Andy Dufresne' (several joined with '; '); NULL for roles other than actor/actress
  PRIMARY KEY (movie_id, person_id, role)
);
CREATE INDEX idx_credits_person ON credits(person_id, role);
CREATE INDEX idx_credits_role ON credits(role);
CREATE INDEX idx_movie_genres_genre ON movie_genres(genre_id);
CREATE INDEX idx_movies_year ON movies(release_year);
"""


def characters(text):
    if not isinstance(text, str):
        return None
    try:
        names = json.loads(text)
        return "; ".join(names) if names else None
    except ValueError:
        return text.strip('[]"') or None


def main(raw_dir, db_path):
    raw = pathlib.Path(raw_dir)

    basics = pd.read_csv(raw / "title.basics.tsv.gz", **READ,
                         usecols=["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult",
                                  "startYear", "runtimeMinutes", "genres"])
    ratings = pd.read_csv(raw / "title.ratings.tsv.gz", **READ)
    films = basics[(basics.titleType == "movie") & (basics.isAdult == "0")].merge(ratings, on="tconst")
    films = films[films.numVotes.astype(int) >= MIN_VOTES]
    keep = set(films.tconst)
    movies = pd.DataFrame({
        "movie_id": films.tconst, "title": films.primaryTitle, "original_title": films.originalTitle,
        "release_year": pd.to_numeric(films.startYear).astype("Int64"),
        "runtime_minutes": pd.to_numeric(films.runtimeMinutes).astype("Int64"),
        "avg_rating": films.averageRating.astype(float), "num_votes": films.numVotes.astype(int),
    }).sort_values("movie_id")
    print(f"movies: {len(movies)} feature films with >= {MIN_VOTES} votes")

    pairs = films[["tconst", "genres"]].dropna().assign(genre=lambda d: d.genres.str.split(",")).explode("genre")
    genre_names = sorted(pairs.genre.unique())
    genres = pd.DataFrame({"genre_id": range(1, len(genre_names) + 1), "genre_name": genre_names})
    gid = dict(zip(genres.genre_name, genres.genre_id))
    movie_genres = pd.DataFrame({"movie_id": pairs.tconst, "genre_id": pairs.genre.map(gid)}).drop_duplicates()

    # cast and crew from the principal credits (big file, so read in chunks)
    parts = []
    for chunk in pd.read_csv(raw / "title.principals.tsv.gz", **READ, chunksize=2_000_000,
                             usecols=["tconst", "ordering", "nconst", "category", "characters"]):
        chunk = chunk[chunk.tconst.isin(keep) & chunk.category.isin(CAST_ROLES | OTHER_ROLES)]
        parts.append(chunk)
    principals = pd.concat(parts, ignore_index=True)
    cast = principals[principals.category.isin(CAST_ROLES)].copy()
    cast["ordering"] = pd.to_numeric(cast.ordering)  # numeric, so 10 sorts after 2
    cast["character_name"] = cast.characters.map(characters)
    # an actor playing two characters is listed twice, so merge those rows
    cast = cast.sort_values(["tconst", "ordering"]).groupby(["tconst", "nconst", "category"], as_index=False).agg(
        ordering=("ordering", "min"),
        character_name=("character_name", lambda v: "; ".join(dict.fromkeys(x for x in v if isinstance(x, str))) or None))
    cast_order = cast.groupby("tconst").ordering.rank(method="first").astype(int)  # 1, 2, 3 among the cast
    credits_cast = pd.DataFrame({"movie_id": cast.tconst, "person_id": cast.nconst, "role": cast.category,
                                 "cast_order": cast_order, "character_name": cast.character_name})
    other = principals[principals.category.isin(OTHER_ROLES)]
    credits_other = pd.DataFrame({"movie_id": other.tconst, "person_id": other.nconst, "role": other.category})

    # directors and writers from the crew file (principals can miss some)
    crew = pd.read_csv(raw / "title.crew.tsv.gz", **READ)
    crew = crew[crew.tconst.isin(keep)]
    crew_rows = []
    for role, col in [("director", "directors"), ("writer", "writers")]:
        x = crew[["tconst", col]].dropna().assign(person=lambda d: d[col].str.split(",")).explode("person")
        crew_rows.append(pd.DataFrame({"movie_id": x.tconst, "person_id": x.person, "role": role}))

    credits = pd.concat([credits_cast, credits_other] + crew_rows, ignore_index=True)
    credits = credits.drop_duplicates(["movie_id", "person_id", "role"])
    credits["cast_order"] = credits.cast_order.astype("Int64")

    needed = set(credits.person_id)
    people_parts = []
    for chunk in pd.read_csv(raw / "name.basics.tsv.gz", **READ, chunksize=2_000_000,
                             usecols=["nconst", "primaryName", "birthYear", "deathYear"]):
        people_parts.append(chunk[chunk.nconst.isin(needed)])
    names = pd.concat(people_parts, ignore_index=True)
    people = pd.DataFrame({
        "person_id": names.nconst, "name": names.primaryName,
        "birth_year": pd.to_numeric(names.birthYear).astype("Int64"),
        "death_year": pd.to_numeric(names.deathYear).astype("Int64"),
    }).dropna(subset=["name"]).drop_duplicates("person_id")
    dropped = (~credits.person_id.isin(set(people.person_id))).sum()
    credits = credits[credits.person_id.isin(set(people.person_id))].copy()
    # renumber the cast order after dropping some credits
    is_cast = credits.cast_order.notna()
    credits.loc[is_cast, "cast_order"] = (credits[is_cast].groupby("movie_id").cast_order
                                          .rank(method="first").astype(int))
    print(f"credits: {len(credits)} rows ({dropped} dropped: person missing from name.basics)")

    path = pathlib.Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(DDL)
    movies.to_sql("movies", con, if_exists="append", index=False)
    genres.to_sql("genres", con, if_exists="append", index=False)
    movie_genres.to_sql("movie_genres", con, if_exists="append", index=False)
    people.to_sql("people", con, if_exists="append", index=False)
    credits.to_sql("credits", con, if_exists="append", index=False, chunksize=50000)
    con.commit()
    con.execute("VACUUM")
    for table in ["movies", "genres", "movie_genres", "people", "credits"]:
        print(table, con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], "rows")
    print(con.execute("SELECT role, COUNT(*) FROM credits GROUP BY role ORDER BY 2 DESC").fetchall())
    con.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
