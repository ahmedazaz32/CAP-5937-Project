"""Question patterns for the movies database (test only)."""
from tmpl_base import Template, pick

DB = "movies"
CAST = "c.role IN ('actor', 'actress')"
DECADES = [1960, 1970, 1980, 1990, 2000, 2010, 2020]

PERSON_JOIN = "FROM credits c JOIN people p ON p.person_id = c.person_id"
MOVIE_PERSON_JOIN = """FROM movies m JOIN credits c ON c.movie_id = m.movie_id
JOIN people p ON p.person_id = c.person_id"""
MOVIE_GENRE_JOIN = """FROM movies m JOIN movie_genres mg ON mg.movie_id = m.movie_id
JOIN genres g ON g.genre_id = mg.genre_id"""


def pools(con):
    q = lambda sql: con.execute(sql).fetchall()
    unique = "p.name IN (SELECT name FROM people GROUP BY name HAVING COUNT(*) = 1)"

    def people(role_filter, min_movies):
        return [dict(person=n) for (n,) in q(f"""SELECT p.name FROM credits c JOIN people p ON p.person_id = c.person_id
            WHERE {role_filter} AND {unique} GROUP BY p.person_id HAVING COUNT(DISTINCT c.movie_id) >= {min_movies}""")]

    directors = people("c.role = 'director'", 3)
    big_directors = people("c.role = 'director'", 6)
    cast = people(CAST, 8)
    composers = people("c.role = 'composer'", 5)
    famous = [dict(title=t, year=y) for t, y in q(
        """SELECT title, release_year FROM movies WHERE num_votes >= 150000
           GROUP BY title, release_year HAVING COUNT(*) = 1""")]
    genres = [g for (g,) in q("""SELECT g.genre_name FROM movie_genres mg JOIN genres g ON g.genre_id = mg.genre_id
                                 GROUP BY g.genre_name HAVING COUNT(*) >= 100""")]
    genre_pairs = [dict(g1=a, g2=b) for a, b in q(
        """SELECT ga.genre_name, gb.genre_name FROM movie_genres a JOIN movie_genres b
           ON a.movie_id = b.movie_id AND a.genre_id < b.genre_id
           JOIN genres ga ON ga.genre_id = a.genre_id JOIN genres gb ON gb.genre_id = b.genre_id
           GROUP BY 1, 2 HAVING COUNT(*) >= 30""")]
    costars = [dict(a=x, b=y) for x, y in q(
        f"""WITH busy AS (SELECT c.person_id FROM credits c JOIN people p ON p.person_id = c.person_id
                          WHERE {CAST} AND {unique} GROUP BY c.person_id HAVING COUNT(*) >= 10),
                 roles AS (SELECT movie_id, person_id FROM credits c WHERE {CAST} AND person_id IN (SELECT person_id FROM busy))
            SELECT pa.name, pb.name FROM roles r1 JOIN roles r2 ON r1.movie_id = r2.movie_id AND r1.person_id < r2.person_id
            JOIN people pa ON pa.person_id = r1.person_id JOIN people pb ON pb.person_id = r2.person_id
            GROUP BY r1.person_id, r2.person_id HAVING COUNT(*) >= 3""")]
    return dict(directors=directors, big_directors=big_directors, cast=cast, composers=composers,
                famous=famous, genres=[dict(genre=g) for g in genres], genre_pairs=genre_pairs,
                costars=costars)


def take(P, r, pool, **extra):
    x = pick(r, P[pool])
    return None if x is None else {**x, **extra}


def year(r):
    return dict(year=r.randrange(1980, 2026))


def decade(r):
    d = pick(r, DECADES)
    return dict(decade=d, decade_end=d + 9)


TEMPLATES = [
    Template(
        "mv_director_count", DB,
        ["How many movies directed by {person} are in the database?",
         "Count the films in the database that {person} directed."],
        f"SELECT COUNT(DISTINCT c.movie_id) {PERSON_JOIN}\nWHERE p.name = '{{person}}' AND c.role = 'director'",
        lambda P, r: take(P, r, "directors"), precision=0, tags=("count_distinct", "join")),
    Template(
        "mv_director_avg_rating", DB,
        ["What is the average IMDb rating of the movies directed by {person}? Round to 2 decimals.",
         "Across all films in the database directed by {person}, what is the mean IMDb rating? Give two decimals."],
        f"SELECT ROUND(AVG(m.avg_rating), 2) {MOVIE_PERSON_JOIN}\nWHERE p.name = '{{person}}' AND c.role = 'director'",
        lambda P, r: take(P, r, "directors"), precision=2, tags=("avg", "join3")),
    Template(
        "mv_cast_count", DB,
        ["In how many movies in the database does {person} appear as a cast member?",
         "How many films in the database list {person} in the cast?"],
        f"SELECT COUNT(DISTINCT c.movie_id) {PERSON_JOIN}\nWHERE p.name = '{{person}}' AND {CAST}",
        lambda P, r: take(P, r, "cast"), precision=0, nonzero=True, tags=("count_distinct", "join", "role_set")),
    Template(
        "mv_cast_top_movie", DB,
        ["Which movie with {person} in the cast has the {metric_word}? Give its title.",
         "Among films in which {person} appears as a cast member, which one has the {metric_word}?"],
        f"SELECT m.title {MOVIE_PERSON_JOIN}\nWHERE p.name = '{{person}}' AND {CAST}\nORDER BY m.{{metric}} DESC LIMIT 1",
        lambda P, r: take(P, r, "cast", **dict(zip(("metric", "metric_word"), pick(r, [
            ("avg_rating", "highest IMDb rating"), ("num_votes", "most IMDb votes")])))),
        tie_sql=f"SELECT m.{{metric}} {MOVIE_PERSON_JOIN} WHERE p.name = '{{person}}' AND {CAST} ORDER BY 1 DESC LIMIT 2",
        tags=("join3", "top1", "role_set")),
    Template(
        "mv_genre_count_year", DB,
        ["How many {genre} movies released in {year} are in the database?",
         "Count the movies from {year} that are tagged with the {genre} genre."],
        f"SELECT COUNT(*) {MOVIE_GENRE_JOIN}\nWHERE g.genre_name = '{{genre}}' AND m.release_year = {{year}}",
        lambda P, r: take(P, r, "genres", **year(r)), precision=0, nonzero=True, tags=("count", "join3")),
    Template(
        "mv_genre_avg_runtime_decade", DB,
        ["What is the average runtime, in minutes, of {genre} movies released in the {decade}s ({decade}-{decade_end})? Round to 1 decimal.",
         "For {genre} films released from {decade} through {decade_end}, what is the mean runtime in minutes? Give one decimal."],
        f"SELECT ROUND(AVG(m.runtime_minutes), 1) {MOVIE_GENRE_JOIN}\nWHERE g.genre_name = '{{genre}}' AND m.release_year BETWEEN {{decade}} AND {{decade_end}}",
        lambda P, r: take(P, r, "genres", **decade(r)), precision=1, tags=("avg", "join3", "range")),
    Template(
        "mv_top_rated_year", DB,
        ["Which movie released in {year} with at least {n} IMDb votes has the highest rating? Give its title.",
         "Among {year} releases with {n} or more IMDb votes, which film is rated highest?"],
        "SELECT title FROM movies WHERE release_year = {year} AND num_votes >= {n} ORDER BY avg_rating DESC LIMIT 1",
        lambda P, r: dict(**year(r), n=pick(r, [50000, 100000, 250000])),
        tie_sql="SELECT avg_rating FROM movies WHERE release_year = {year} AND num_votes >= {n} ORDER BY 1 DESC LIMIT 2",
        tags=("filter", "top1")),
    Template(
        "mv_most_voted_genre_year", DB,
        ["Which {genre} movie released in {year} received the most IMDb votes? Give its title.",
         "Of the {genre} films from {year}, which one has the largest number of IMDb votes?"],
        f"SELECT m.title {MOVIE_GENRE_JOIN}\nWHERE g.genre_name = '{{genre}}' AND m.release_year = {{year}} ORDER BY m.num_votes DESC LIMIT 1",
        lambda P, r: take(P, r, "genres", **year(r)),
        tie_sql=f"SELECT m.num_votes {MOVIE_GENRE_JOIN} WHERE g.genre_name = '{{genre}}' AND m.release_year = {{year}} ORDER BY 1 DESC LIMIT 2",
        tags=("join3", "top1")),
    Template(
        "mv_best_genre_decade", DB,
        ["Among movies released in the {decade}s ({decade}-{decade_end}), which genre has the highest average IMDb rating, counting only genres with at least {n} such movies?",
         "For films from {decade} through {decade_end}, which genre with {n} or more movies has the best average rating?"],
        f"""SELECT g.genre_name {MOVIE_GENRE_JOIN}
WHERE m.release_year BETWEEN {{decade}} AND {{decade_end}}
GROUP BY g.genre_name HAVING COUNT(*) >= {{n}} ORDER BY AVG(m.avg_rating) DESC LIMIT 1""",
        lambda P, r: dict(**decade(r), n=pick(r, [20, 50, 100])),
        tie_sql=f"""SELECT AVG(m.avg_rating) {MOVIE_GENRE_JOIN} WHERE m.release_year BETWEEN {{decade}} AND {{decade_end}}
GROUP BY g.genre_name HAVING COUNT(*) >= {{n}} ORDER BY 1 DESC LIMIT 2""",
        tags=("group", "having", "join3", "top1")),
    Template(
        "mv_top_billed_cast", DB,
        ["Who are the top {k} billed cast members of {title} ({year})? List them in billing order.",
         "List, in billing order, the first {k} people in the cast of {title} ({year})."],
        f"""SELECT p.name {MOVIE_PERSON_JOIN}
WHERE m.title = '{{title}}' AND m.release_year = {{year}} AND {CAST} AND c.cast_order <= {{k}}
ORDER BY c.cast_order""",
        lambda P, r: take(P, r, "famous", k=pick(r, [2, 3])), ordered=True, min_rows=2,
        tags=("join3", "ranked_list", "role_set")),
    Template(
        "mv_director_of_movie", DB,
        ["Who directed {title} ({year})?",
         "Name the director or directors of the {year} film {title}."],
        f"SELECT p.name {MOVIE_PERSON_JOIN}\nWHERE m.title = '{{title}}' AND m.release_year = {{year}} AND c.role = 'director'",
        lambda P, r: take(P, r, "famous"), max_rows=4, tags=("join3", "lookup")),
    Template(
        "mv_costar_count", DB,
        ["In how many movies in the database do {a} and {b} both appear in the cast?",
         "How many films in the database feature both {a} and {b} as cast members?"],
        f"""SELECT COUNT(DISTINCT c1.movie_id) FROM credits c1 JOIN credits c2 ON c2.movie_id = c1.movie_id
JOIN people p1 ON p1.person_id = c1.person_id JOIN people p2 ON p2.person_id = c2.person_id
WHERE p1.name = '{{a}}' AND p2.name = '{{b}}'
  AND c1.role IN ('actor', 'actress') AND c2.role IN ('actor', 'actress')""",
        lambda P, r: take(P, r, "costars"), precision=0, nonzero=True, tags=("self_join", "count_distinct", "role_set")),
    Template(
        "mv_genre_share_year", DB,
        ["What percentage of the movies released in {year} are tagged with the {genre} genre? Round to 1 decimal.",
         "Of all films from {year} in the database, what share (as a percentage with one decimal) carry the {genre} genre?"],
        f"""SELECT ROUND(100.0 * (SELECT COUNT(*) {MOVIE_GENRE_JOIN} WHERE g.genre_name = '{{genre}}' AND m.release_year = {{year}})
       / (SELECT COUNT(*) FROM movies WHERE release_year = {{year}}), 1)""",
        lambda P, r: take(P, r, "genres", **year(r)), precision=1, nonzero=True, tags=("ratio", "subquery")),
    Template(
        "mv_long_movies_decade", DB,
        ["How many movies released in the {decade}s ({decade}-{decade_end}) run longer than {n} minutes?",
         "Count the films from {decade} through {decade_end} whose runtime is over {n} minutes."],
        "SELECT COUNT(*) FROM movies WHERE release_year BETWEEN {decade} AND {decade_end} AND runtime_minutes > {n}",
        lambda P, r: dict(**decade(r), n=pick(r, [150, 165, 180])), precision=0, nonzero=True, tags=("count", "range")),
    Template(
        "mv_director_favorite_actor", DB,
        ["Which actor or actress appears in the most movies directed by {person}?",
         "Who is the cast member that {person} has worked with most often as director, counted by number of films?"],
        f"""SELECT p.name FROM credits d JOIN people dp ON dp.person_id = d.person_id
JOIN credits c ON c.movie_id = d.movie_id JOIN people p ON p.person_id = c.person_id
WHERE dp.name = '{{person}}' AND d.role = 'director' AND {CAST}
GROUP BY c.person_id ORDER BY COUNT(DISTINCT c.movie_id) DESC LIMIT 1""",
        lambda P, r: take(P, r, "big_directors"),
        tie_sql=f"""SELECT COUNT(DISTINCT c.movie_id) FROM credits d JOIN people dp ON dp.person_id = d.person_id
JOIN credits c ON c.movie_id = d.movie_id WHERE dp.name = '{{person}}' AND d.role = 'director' AND {CAST}
GROUP BY c.person_id ORDER BY 1 DESC LIMIT 2""",
        tags=("self_join", "group", "top1", "role_set")),
    Template(
        "mv_composer_count", DB,
        ["For how many movies in the database did {person} compose the music?",
         "How many films in the database credit {person} as composer?"],
        f"SELECT COUNT(DISTINCT c.movie_id) {PERSON_JOIN}\nWHERE p.name = '{{person}}' AND c.role = 'composer'",
        lambda P, r: take(P, r, "composers"), precision=0, tags=("count_distinct", "join")),
    Template(
        "mv_directors_born_decade", DB,
        ["How many different directors in the database were born in the {decade}s ({decade}-{decade_end})?",
         "Count the distinct people credited as director in the database whose birth year is between {decade} and {decade_end}."],
        f"SELECT COUNT(DISTINCT p.person_id) {PERSON_JOIN}\nWHERE c.role = 'director' AND p.birth_year BETWEEN {{decade}} AND {{decade_end}}",
        lambda P, r: (lambda d: dict(decade=d, decade_end=d + 9))(pick(r, [1920, 1930, 1940, 1950, 1960, 1970, 1980, 1990])),
        precision=0, nonzero=True, tags=("count_distinct", "join", "range")),
    Template(
        "mv_cast_earliest_movie", DB,
        ["What is the earliest movie in the database with {person} in the cast? Give its title.",
         "Among films listing {person} as a cast member, which one was released first?"],
        f"SELECT m.title {MOVIE_PERSON_JOIN}\nWHERE p.name = '{{person}}' AND {CAST}\nORDER BY m.release_year ASC LIMIT 1",
        lambda P, r: take(P, r, "cast"),
        tie_sql=f"SELECT m.release_year {MOVIE_PERSON_JOIN} WHERE p.name = '{{person}}' AND {CAST} ORDER BY 1 ASC LIMIT 2",
        tags=("join3", "top1", "role_set")),
    Template(
        "mv_two_genres_count", DB,
        ["How many movies in the database are tagged with both {g1} and {g2}?",
         "Count the films that carry both the {g1} genre and the {g2} genre."],
        """SELECT COUNT(*) FROM movie_genres a JOIN movie_genres b ON b.movie_id = a.movie_id
JOIN genres ga ON ga.genre_id = a.genre_id JOIN genres gb ON gb.genre_id = b.genre_id
WHERE ga.genre_name = '{g1}' AND gb.genre_name = '{g2}'""",
        lambda P, r: take(P, r, "genre_pairs"), precision=0, nonzero=True, tags=("self_join", "count")),
]
