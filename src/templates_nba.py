"""Question patterns for the NBA database (seasons 2023-24 to 2025-26)."""
from tmpl_base import Template, pick

DB = "nba"
SEASONS = ["2023-24", "2024-25", "2025-26"]
RS = "g.season_type = 'Regular Season'"

PLAYER_TOTALS = [  # column, phrase for "most ...", word for totals
    ("points", "scored the most total points", "points"),
    ("reb", "grabbed the most total rebounds", "rebounds"),
    ("ast", "had the most total assists", "assists"),
    ("fg3m", "made the most three-pointers", "three-pointers made"),
    ("stl", "had the most steals", "steals"),
    ("blk", "blocked the most shots", "blocks"),
]
PER_GAME = [("points", "points"), ("reb", "rebounds"), ("ast", "assists"), ("stl", "steals"), ("blk", "blocks")]
TEAM_TOTALS = [
    ("fg3m", "made the most three-pointers"), ("ftm", "made the most free throws"),
    ("tov", "committed the most turnovers"), ("stl", "had the most steals"),
    ("blk", "had the most blocks"), ("ast", "had the most assists"),
]
TEAM_PER_GAME = [("points", "points"), ("reb", "rebounds"), ("ast", "assists"),
                 ("fg3m", "three-pointers made"), ("tov", "turnovers")]
SHOOTING = [("fgm", "fga", "field-goal"), ("fg3m", "fg3a", "three-point"), ("ftm", "fta", "free-throw")]
GAME_THRESHOLDS = [("points", 20, "scored 20 or more points"), ("points", 30, "scored 30 or more points"),
                   ("points", 40, "scored 40 or more points"), ("reb", 10, "grabbed 10 or more rebounds"),
                   ("reb", 15, "grabbed 15 or more rebounds"), ("ast", 10, "had 10 or more assists")]
SINGLE_GAME = [("points", "points"), ("reb", "rebounds"), ("ast", "assists"),
               ("stl", "steals"), ("blk", "blocks"), ("fg3m", "three-pointers made")]
DIVISIONS = ["Atlantic", "Central", "Southeast", "Northwest", "Pacific", "Southwest"]

PLAYER_FROM = """FROM player_game_stats ps JOIN games g ON g.game_id = ps.game_id
JOIN players p ON p.player_id = ps.player_id"""
TEAM_FROM = """FROM team_game_stats s JOIN games g ON g.game_id = s.game_id
JOIN teams t ON t.team_id = s.team_id"""


def pools(con):
    q = lambda sql: con.execute(sql).fetchall()
    team_season = [dict(team=t, season=s) for t, s in q(
        "SELECT t.full_name, g.season FROM teams t CROSS JOIN (SELECT DISTINCT season FROM games) g")]
    players = [dict(player=n, season=s) for n, s in q(
        """SELECT p.full_name, g.season FROM player_game_stats ps JOIN games g ON g.game_id = ps.game_id
           JOIN players p ON p.player_id = ps.player_id WHERE g.season_type = 'Regular Season'
           GROUP BY ps.player_id, g.season HAVING COUNT(*) >= 50 AND AVG(ps.points) >= 12""")]
    playoff_players = [dict(player=n, season=s) for n, s in q(
        """SELECT p.full_name, g.season FROM player_game_stats ps JOIN games g ON g.game_id = ps.game_id
           JOIN players p ON p.player_id = ps.player_id WHERE g.season_type = 'Playoffs'
           GROUP BY ps.player_id, g.season HAVING COUNT(*) >= 4 AND AVG(ps.points) >= 10""")]
    playoff_teams = [dict(team=t, season=s) for t, s in q(
        """SELECT DISTINCT t.full_name, g.season FROM team_game_stats s JOIN games g ON g.game_id = s.game_id
           JOIN teams t ON t.team_id = s.team_id WHERE g.season_type = 'Playoffs'""")]
    matchups = [dict(t1=a, t2=b, season=s) for a, b, s in q(
        """SELECT h.full_name, a.full_name, g.season FROM games g JOIN teams h ON h.team_id = g.home_team_id
           JOIN teams a ON a.team_id = g.away_team_id WHERE g.season_type = 'Regular Season'
           GROUP BY 1, 2, 3""")]
    return dict(team_season=team_season, players=players, playoff_players=playoff_players,
                playoff_teams=playoff_teams, matchups=matchups)


def season(r):
    return dict(season=pick(r, SEASONS))


def take(P, r, pool, **extra):
    x = pick(r, P[pool])
    return None if x is None else {**x, **extra}


def choose(r, options, names):
    return dict(zip(names, pick(r, options)))


TEMPLATES = [
    Template(
        "nba_team_wins", DB,
        ["How many regular-season games did the {team} win in {season}?",
         "What was the regular-season win total of the {team} in the {season} season?"],
        f"SELECT SUM(s.won) {TEAM_FROM}\nWHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS}",
        lambda P, r: take(P, r, "team_season"), precision=0, nonzero=True, tags=("sum", "join", "season_type")),
    Template(
        "nba_venue_wins", DB,
        ["How many {venue} games did the {team} win in the {season} regular season?",
         "In the {season} regular season, how many games did the {team} win {venue_at}?"],
        f"SELECT SUM(s.won) {TEAM_FROM}\nWHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS} AND s.is_home = {{home}}",
        lambda P, r: take(P, r, "team_season", **choose(r, [("home", "at home", 1), ("road", "on the road", 0)],
                                                         ("venue", "venue_at", "home"))),
        precision=0, nonzero=True, tags=("sum", "join", "season_type")),
    Template(
        "nba_team_per_game", DB,
        ["How many {stat_word} per game did the {team} average in the {season} regular season? Round to 1 decimal.",
         "During the {season} regular season, what was the average number of {stat_word} per game for the {team}? Give one decimal."],
        f"SELECT ROUND(AVG(s.{{stat}}), 1) {TEAM_FROM}\nWHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS}",
        lambda P, r: take(P, r, "team_season", **choose(r, TEAM_PER_GAME, ("stat", "stat_word"))),
        precision=1, tags=("avg", "join", "season_type")),
    Template(
        "nba_team_leader", DB,
        ["Which {team} player {phrase} in the {season} regular season?",
         "In the {season} regular season, who {phrase} for the {team}?"],
        f"""SELECT p.full_name {PLAYER_FROM}
JOIN teams t ON t.team_id = ps.team_id
WHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS}
GROUP BY ps.player_id ORDER BY SUM(ps.{{stat}}) DESC LIMIT 1""",
        lambda P, r: take(P, r, "team_season", **choose(r, PLAYER_TOTALS, ("stat", "phrase", "word"))),
        tie_sql=f"""SELECT SUM(ps.{{stat}}) FROM player_game_stats ps JOIN games g ON g.game_id = ps.game_id
JOIN teams t ON t.team_id = ps.team_id WHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS}
GROUP BY ps.player_id ORDER BY 1 DESC LIMIT 2""",
        tags=("group", "join3", "top1", "season_type")),
    Template(
        "nba_per_game_leader", DB,
        ["Among players who appeared in at least {n} regular-season games in {season}, who averaged the most {stat_word} per game?",
         "Who led the {season} regular season in {stat_word} per game, counting only players with {n} or more games played?"],
        f"""SELECT p.full_name {PLAYER_FROM}
WHERE g.season = '{{season}}' AND {RS}
GROUP BY ps.player_id HAVING COUNT(*) >= {{n}} ORDER BY AVG(ps.{{stat}}) DESC LIMIT 1""",
        lambda P, r: dict(**season(r), n=pick(r, [50, 60, 65]), **choose(r, PER_GAME, ("stat", "stat_word"))),
        tie_sql=f"""SELECT AVG(ps.{{stat}}) FROM player_game_stats ps JOIN games g ON g.game_id = ps.game_id
WHERE g.season = '{{season}}' AND {RS} GROUP BY ps.player_id HAVING COUNT(*) >= {{n}} ORDER BY 1 DESC LIMIT 2""",
        tags=("group", "having", "avg", "top1", "season_type")),
    Template(
        "nba_player_playoff_total", DB,
        ["How many total {stat_word} did {player} record in the {season} playoffs?",
         "In the {season} postseason, what was {player}'s total number of {stat_word}?"],
        f"SELECT SUM(ps.{{stat}}) {PLAYER_FROM}\nWHERE p.full_name = '{{player}}' AND g.season = '{{season}}' AND g.season_type = 'Playoffs'",
        lambda P, r: take(P, r, "playoff_players", **choose(r, [("points", "points"), ("reb", "rebounds"), ("ast", "assists")],
                                                             ("stat", "stat_word"))),
        precision=0, nonzero=True, tags=("sum", "join", "season_type")),
    Template(
        "nba_team_total_leader", DB,
        ["Which team {phrase} in the {season} regular season?",
         "In the {season} regular season, which NBA team {phrase} in total?"],
        f"SELECT t.full_name {TEAM_FROM}\nWHERE g.season = '{{season}}' AND {RS}\nGROUP BY t.full_name ORDER BY SUM(s.{{stat}}) DESC LIMIT 1",
        lambda P, r: dict(**season(r), **choose(r, TEAM_TOTALS, ("stat", "phrase"))),
        tie_sql=f"SELECT SUM(s.{{stat}}) FROM team_game_stats s JOIN games g ON g.game_id = s.game_id WHERE g.season = '{{season}}' AND {RS} GROUP BY s.team_id ORDER BY 1 DESC LIMIT 2",
        tags=("group", "join", "top1", "season_type")),
    Template(
        "nba_highest_combined_score", DB,
        ["What was the highest combined score (both teams' points) in a {season} regular-season game involving the {team}?",
         "In the {season} regular season, what was the most total points scored by both teams in a single {team} game?"],
        f"""SELECT MAX(g.home_points + g.away_points) FROM games g JOIN teams t ON t.team_id IN (g.home_team_id, g.away_team_id)
WHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS}""",
        lambda P, r: take(P, r, "team_season"), precision=0, tags=("max", "expression", "season_type")),
    Template(
        "nba_games_between", DB,
        ["How many times did the {t1} and the {t2} play each other in the {season} regular season?",
         "In the {season} regular season, how many games were played between the {t1} and the {t2}?"],
        f"""SELECT COUNT(*) FROM games g JOIN teams h ON h.team_id = g.home_team_id JOIN teams a ON a.team_id = g.away_team_id
WHERE g.season = '{{season}}' AND {RS}
  AND ((h.full_name = '{{t1}}' AND a.full_name = '{{t2}}') OR (h.full_name = '{{t2}}' AND a.full_name = '{{t1}}'))""",
        lambda P, r: take(P, r, "matchups"), precision=0, tags=("count", "logic", "double_join")),
    Template(
        "nba_player_shooting_pct", DB,
        ["What was {player}'s {shot} percentage in the {season} regular season, computed as total made divided by total attempted? Give it as a percentage rounded to 1 decimal.",
         "Using season totals (made divided by attempted), what {shot} percentage did {player} shoot in the {season} regular season? Answer as a percentage with one decimal."],
        f"SELECT ROUND(100.0 * SUM(ps.{{made}}) / SUM(ps.{{att}}), 1) {PLAYER_FROM}\nWHERE p.full_name = '{{player}}' AND g.season = '{{season}}' AND {RS}",
        lambda P, r: take(P, r, "players", **choose(r, SHOOTING, ("made", "att", "shot"))),
        precision=1, nonzero=True, tags=("ratio", "join", "season_type")),
    Template(
        "nba_conference_record_extreme", DB,
        ["Which {conf}ern Conference team had the {dir_word} regular-season wins in {season}?",
         "In the {season} regular season, which team in the {conf}ern Conference won the {dir_word} games?"],
        f"""SELECT t.full_name {TEAM_FROM}
WHERE g.season = '{{season}}' AND {RS} AND t.conference = '{{conf}}'
GROUP BY t.full_name ORDER BY SUM(s.won) {{dir}} LIMIT 1""",
        lambda P, r: dict(**season(r), conf=pick(r, ["East", "West"]),
                          **choose(r, [("DESC", "most"), ("ASC", "fewest")], ("dir", "dir_word"))),
        tie_sql=f"""SELECT SUM(s.won) FROM team_game_stats s JOIN games g ON g.game_id = s.game_id JOIN teams t ON t.team_id = s.team_id
WHERE g.season = '{{season}}' AND {RS} AND t.conference = '{{conf}}' GROUP BY t.full_name ORDER BY 1 {{dir}} LIMIT 2""",
        tags=("group", "join", "top1", "season_type")),
    Template(
        "nba_player_threshold_games", DB,
        ["How many {season} regular-season games were there in which {player} {phrase}?",
         "During the {season} regular season, how many games did {player} have in which he {phrase}?"],
        f"SELECT COUNT(*) {PLAYER_FROM}\nWHERE p.full_name = '{{player}}' AND g.season = '{{season}}' AND {RS} AND ps.{{stat}} >= {{n}}",
        lambda P, r: take(P, r, "players", **choose(r, GAME_THRESHOLDS, ("stat", "n", "phrase"))),
        precision=0, nonzero=True, tags=("count", "filter", "season_type")),
    Template(
        "nba_team_double_doubles", DB,
        ["Which {team} player recorded the most double-doubles in the {season} regular season? A double-double means 10 or more in at least two of points, rebounds, assists, steals and blocks.",
         "Counting a double-double as at least 10 in two or more of points, rebounds, assists, steals and blocks, who had the most double-doubles for the {team} in the {season} regular season?"],
        f"""SELECT p.full_name {PLAYER_FROM}
JOIN teams t ON t.team_id = ps.team_id
WHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS}
  AND ((ps.points >= 10) + (ps.reb >= 10) + (ps.ast >= 10) + (ps.stl >= 10) + (ps.blk >= 10)) >= 2
GROUP BY ps.player_id ORDER BY COUNT(*) DESC LIMIT 1""",
        lambda P, r: take(P, r, "team_season"),
        tie_sql=f"""SELECT COUNT(*) FROM player_game_stats ps JOIN games g ON g.game_id = ps.game_id JOIN teams t ON t.team_id = ps.team_id
WHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS}
  AND ((ps.points >= 10) + (ps.reb >= 10) + (ps.ast >= 10) + (ps.stl >= 10) + (ps.blk >= 10)) >= 2
GROUP BY ps.player_id ORDER BY 1 DESC LIMIT 2""",
        tags=("group", "logic", "top1", "season_type")),
    Template(
        "nba_avg_win_margin", DB,
        ["In the {season} regular season, what was the average margin of victory for the {team} in {venue} wins? Round to 1 decimal.",
         "When the {team} won {venue_at} during the {season} regular season, by how many points did they win on average? One decimal."],
        f"""SELECT ROUND(AVG(g.{{side}}_points - g.{{other}}_points), 1) FROM games g JOIN teams t ON t.team_id = g.{{side}}_team_id
WHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS} AND g.{{side}}_points > g.{{other}}_points""",
        lambda P, r: take(P, r, "team_season", **choose(r, [("home", "at home", "home", "away"), ("road", "on the road", "away", "home")],
                                                         ("venue", "venue_at", "side", "other"))),
        precision=1, tags=("avg", "expression", "season_type")),
    Template(
        "nba_points_allowed_extreme", DB,
        ["Which team allowed the {dir_word} points per game in the {season} regular season?",
         "In the {season} regular season, which defense gave up the {dir_word} points per game on average?"],
        f"""SELECT t.full_name FROM (
  SELECT home_team_id AS team_id, away_points AS allowed FROM games g WHERE g.season = '{{season}}' AND {RS}
  UNION ALL
  SELECT away_team_id, home_points FROM games g WHERE g.season = '{{season}}' AND {RS}
) x JOIN teams t ON t.team_id = x.team_id GROUP BY t.full_name ORDER BY AVG(x.allowed) {{dir}} LIMIT 1""",
        lambda P, r: dict(**season(r), **choose(r, [("ASC", "fewest"), ("DESC", "most")], ("dir", "dir_word"))),
        tie_sql=f"""SELECT AVG(x.allowed) FROM (
  SELECT home_team_id AS team_id, away_points AS allowed FROM games g WHERE g.season = '{{season}}' AND {RS}
  UNION ALL SELECT away_team_id, home_points FROM games g WHERE g.season = '{{season}}' AND {RS}
) x GROUP BY x.team_id ORDER BY 1 {{dir}} LIMIT 2""",
        tags=("union", "group", "top1", "season_type")),
    Template(
        "nba_team_playoff_wins", DB,
        ["How many playoff games did the {team} win in {season}?",
         "In the {season} postseason, how many games did the {team} win?"],
        f"SELECT SUM(s.won) {TEAM_FROM}\nWHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND g.season_type = 'Playoffs'",
        lambda P, r: take(P, r, "playoff_teams"), precision=0, nonzero=True, tags=("sum", "join", "season_type")),
    Template(
        "nba_single_game_max", DB,
        ["What was the most {stat_word} any player recorded in a single {season} {stype_word} game?",
         "In the {season} {stype_word}, what was the highest single-game total of {stat_word} by one player?"],
        "SELECT MAX(ps.{stat}) FROM player_game_stats ps JOIN games g ON g.game_id = ps.game_id\nWHERE g.season = '{season}' AND g.season_type = '{stype}'",
        lambda P, r: dict(**season(r), **choose(r, SINGLE_GAME, ("stat", "stat_word")),
                          **choose(r, [("Regular Season", "regular-season"), ("Playoffs", "playoff")], ("stype", "stype_word"))),
        precision=0, tags=("max", "join", "season_type")),
    Template(
        "nba_distinct_players_team", DB,
        ["How many different players appeared in at least one game for the {team} in the {season} regular season?",
         "In the {season} regular season, how many distinct players did the {team} use?"],
        f"""SELECT COUNT(DISTINCT ps.player_id) FROM player_game_stats ps JOIN games g ON g.game_id = ps.game_id
JOIN teams t ON t.team_id = ps.team_id WHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS}""",
        lambda P, r: take(P, r, "team_season"), precision=0, tags=("count_distinct", "join", "season_type")),
    Template(
        "nba_division_winner", DB,
        ["Which team won the most regular-season games in the {division} Division in {season}?",
         "In the {season} regular season, which {division} Division team had the most wins?"],
        f"""SELECT t.full_name {TEAM_FROM}
WHERE g.season = '{{season}}' AND {RS} AND t.division = '{{division}}'
GROUP BY t.full_name ORDER BY SUM(s.won) DESC LIMIT 1""",
        lambda P, r: dict(**season(r), division=pick(r, DIVISIONS)),
        tie_sql=f"""SELECT SUM(s.won) FROM team_game_stats s JOIN games g ON g.game_id = s.game_id JOIN teams t ON t.team_id = s.team_id
WHERE g.season = '{{season}}' AND {RS} AND t.division = '{{division}}' GROUP BY t.full_name ORDER BY 1 DESC LIMIT 2""",
        tags=("group", "join", "top1", "season_type")),
    Template(
        "nba_player_per_game", DB,
        ["How many {stat_word} per game did {player} average in the {season} regular season? Round to 1 decimal.",
         "What was {player}'s {stat_word}-per-game average over the {season} regular season? Give one decimal."],
        f"SELECT ROUND(AVG(ps.{{stat}}), 1) {PLAYER_FROM}\nWHERE p.full_name = '{{player}}' AND g.season = '{{season}}' AND {RS}",
        lambda P, r: take(P, r, "players", **choose(r, [("points", "points"), ("reb", "rebounds"), ("ast", "assists"),
                                                        ("minutes", "minutes")], ("stat", "stat_word"))),
        precision=1, tags=("avg", "join", "season_type")),
    Template(
        "nba_team_single_game_extreme", DB,
        ["What was the {dir_word} number of points the {team} scored in a single {season} regular-season game?",
         "In the {season} regular season, what was the {dir_word} single-game point total for the {team}?"],
        f"SELECT {{agg}}(s.points) {TEAM_FROM}\nWHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS}",
        lambda P, r: take(P, r, "team_season", **choose(r, [("MAX", "most"), ("MIN", "fewest")], ("agg", "dir_word"))),
        precision=0, tags=("max", "join", "season_type")),
    Template(
        "nba_team_season_total", DB,
        ["How many {stat_word} did the {team} make in total during the {season} regular season?",
         "In the {season} regular season, what was the total number of {stat_word} made by the {team}?"],
        f"SELECT SUM(s.{{stat}}) {TEAM_FROM}\nWHERE t.full_name = '{{team}}' AND g.season = '{{season}}' AND {RS}",
        lambda P, r: take(P, r, "team_season", **choose(r, [("ftm", "free throws"), ("fg3m", "three-pointers"), ("fgm", "field goals")],
                                                         ("stat", "stat_word"))),
        precision=0, tags=("sum", "join", "season_type")),
    Template(
        "nba_players_over_points", DB,
        ["Which players scored at least {n} total points in the {season} regular season? List their names.",
         "List every player with {n} or more points over the {season} regular season."],
        f"""SELECT p.full_name {PLAYER_FROM}
WHERE g.season = '{{season}}' AND {RS} GROUP BY ps.player_id HAVING SUM(ps.points) >= {{n}}""",
        lambda P, r: dict(**season(r), n=pick(r, [1800, 2000, 2200])), min_rows=2,
        tags=("group", "having", "list", "season_type")),
    Template(
        "nba_neutral_site_dates", DB,
        ["On which dates were {season} regular-season games played at neutral sites? List the dates as YYYY-MM-DD.",
         "List the dates (YYYY-MM-DD) of every neutral-site game in the {season} regular season."],
        f"SELECT DISTINCT g.game_date FROM games g WHERE g.season = '{{season}}' AND {RS} AND g.neutral_site = 1",
        lambda P, r: season(r), tags=("filter", "list", "season_type")),
    Template(
        "nba_home_win_pct", DB,
        ["What percentage of {season} {stype_word} games were won by the home team? Round to 1 decimal.",
         "In the {season} {stype_word}, how often did the home team win, as a percentage with one decimal?"],
        "SELECT ROUND(100.0 * SUM(CASE WHEN home_points > away_points THEN 1 ELSE 0 END) / COUNT(*), 1) FROM games\nWHERE season = '{season}' AND season_type = '{stype}'",
        lambda P, r: dict(**season(r), **choose(r, [("Regular Season", "regular-season"), ("Playoffs", "playoff")],
                                                ("stype", "stype_word"))),
        precision=1, tags=("ratio", "case", "season_type")),
    Template(
        "nba_road_wins_leader", DB,
        ["Which {conf}ern Conference team won the most road games in the {season} regular season?",
         "In the {season} regular season, which team from the {conf}ern Conference had the most wins away from home?"],
        f"""SELECT t.full_name {TEAM_FROM}
WHERE g.season = '{{season}}' AND {RS} AND t.conference = '{{conf}}' AND s.is_home = 0
GROUP BY t.full_name ORDER BY SUM(s.won) DESC LIMIT 1""",
        lambda P, r: dict(**season(r), conf=pick(r, ["East", "West"])),
        tie_sql=f"""SELECT SUM(s.won) FROM team_game_stats s JOIN games g ON g.game_id = s.game_id JOIN teams t ON t.team_id = s.team_id
WHERE g.season = '{{season}}' AND {RS} AND t.conference = '{{conf}}' AND s.is_home = 0 GROUP BY t.full_name ORDER BY 1 DESC LIMIT 2""",
        tags=("group", "join", "top1", "season_type")),
    Template(
        "nba_head_to_head_wins", DB,
        ["How many regular-season games did the {t1} win against the {t2} in {season}?",
         "In the {season} regular season, how many times did the {t1} beat the {t2}?"],
        f"""SELECT COUNT(*) {TEAM_FROM}
JOIN teams o ON o.team_id = CASE WHEN g.home_team_id = s.team_id THEN g.away_team_id ELSE g.home_team_id END
WHERE t.full_name = '{{t1}}' AND o.full_name = '{{t2}}' AND g.season = '{{season}}' AND {RS} AND s.won = 1""",
        lambda P, r: take(P, r, "matchups"), precision=0, nonzero=True, tags=("count", "join3", "case", "season_type")),
]
