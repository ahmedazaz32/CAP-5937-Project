"""Build the NBA database from the game logs saved by download_nba.py.

Usage: python src/build_nba.py data/raw/nba data/db/nba.db
"""
import pathlib
import sqlite3
import sys

import pandas as pd

SEASONS = ["2023-24", "2024-25", "2025-26"]
SEASON_TYPES = {"regular": "Regular Season", "playoffs": "Playoffs"}

DIVISIONS = {
    "Atlantic": ("East", ["BOS", "BKN", "NYK", "PHI", "TOR"]),
    "Central": ("East", ["CHI", "CLE", "DET", "IND", "MIL"]),
    "Southeast": ("East", ["ATL", "CHA", "MIA", "ORL", "WAS"]),
    "Northwest": ("West", ["DEN", "MIN", "OKC", "POR", "UTA"]),
    "Pacific": ("West", ["GSW", "LAC", "LAL", "PHX", "SAC"]),
    "Southwest": ("West", ["DAL", "HOU", "MEM", "NOP", "SAS"]),
}

DDL = """
CREATE TABLE teams (
  team_id INTEGER PRIMARY KEY,
  abbreviation TEXT NOT NULL,   -- e.g. 'BOS', 'ORL'
  full_name TEXT NOT NULL,      -- e.g. 'Boston Celtics', 'Orlando Magic'
  nickname TEXT NOT NULL,       -- e.g. 'Celtics'
  city TEXT NOT NULL,
  state TEXT NOT NULL,
  year_founded INTEGER,
  conference TEXT NOT NULL,     -- 'East' or 'West'
  division TEXT NOT NULL        -- e.g. 'Atlantic', 'Southeast'
);
CREATE TABLE players (
  player_id INTEGER PRIMARY KEY,
  full_name TEXT NOT NULL,      -- e.g. 'Paolo Banchero'
  first_name TEXT,
  last_name TEXT
);
CREATE TABLE games (            -- one row per game, seasons 2023-24 to 2025-26
  game_id TEXT PRIMARY KEY,
  season TEXT NOT NULL,         -- e.g. '2024-25' (runs October to June)
  season_type TEXT NOT NULL,    -- 'Regular Season' or 'Playoffs'
  game_date TEXT NOT NULL,      -- YYYY-MM-DD
  home_team_id INTEGER NOT NULL REFERENCES teams(team_id),
  away_team_id INTEGER NOT NULL REFERENCES teams(team_id),
  home_points INTEGER NOT NULL,
  away_points INTEGER NOT NULL,
  neutral_site INTEGER NOT NULL  -- 1 if played at a neutral venue (international games, NBA Cup semifinals); home team is the official designation
);
CREATE TABLE team_game_stats (  -- one row per team per game (two rows per game)
  game_id TEXT NOT NULL REFERENCES games(game_id),
  team_id INTEGER NOT NULL REFERENCES teams(team_id),
  is_home INTEGER NOT NULL,     -- 1 if this team was the home team
  won INTEGER NOT NULL,         -- 1 win, 0 loss
  points INTEGER,
  fgm INTEGER,                  -- field goals made (includes three-pointers)
  fga INTEGER,                  -- field goals attempted
  fg3m INTEGER,                 -- three-pointers made
  fg3a INTEGER,                 -- three-pointers attempted
  ftm INTEGER,                  -- free throws made
  fta INTEGER,                  -- free throws attempted
  oreb INTEGER,                 -- offensive rebounds
  dreb INTEGER,                 -- defensive rebounds
  reb INTEGER,                  -- total rebounds
  ast INTEGER,                  -- assists
  stl INTEGER,                  -- steals
  blk INTEGER,                  -- blocks
  tov INTEGER,                  -- turnovers
  pf INTEGER,                   -- personal fouls
  plus_minus INTEGER,           -- point margin for this team
  PRIMARY KEY (game_id, team_id)
);
CREATE TABLE player_game_stats (  -- one row per player who appeared in a game
  game_id TEXT NOT NULL REFERENCES games(game_id),
  player_id INTEGER NOT NULL REFERENCES players(player_id),
  team_id INTEGER NOT NULL REFERENCES teams(team_id),
  minutes INTEGER,
  points INTEGER,
  reb INTEGER,
  ast INTEGER,
  stl INTEGER,
  blk INTEGER,
  tov INTEGER,
  fgm INTEGER,
  fga INTEGER,
  fg3m INTEGER,
  fg3a INTEGER,
  ftm INTEGER,
  fta INTEGER,
  oreb INTEGER,
  dreb INTEGER,
  pf INTEGER,
  plus_minus INTEGER,           -- team point margin while this player was on the court
  PRIMARY KEY (game_id, player_id)
);
CREATE INDEX idx_games_season ON games(season, season_type);
CREATE INDEX idx_tgs_team ON team_game_stats(team_id);
CREATE INDEX idx_pgs_player ON player_game_stats(player_id);
CREATE INDEX idx_pgs_team ON player_game_stats(team_id);
"""

STAT_COLS = {
    "PTS": "points", "FGM": "fgm", "FGA": "fga", "FG3M": "fg3m", "FG3A": "fg3a",
    "FTM": "ftm", "FTA": "fta", "OREB": "oreb", "DREB": "dreb", "REB": "reb",
    "AST": "ast", "STL": "stl", "BLK": "blk", "TOV": "tov", "PF": "pf",
    "PLUS_MINUS": "plus_minus",
}


def load_logs(raw, level):
    frames = []
    for season in SEASONS:
        for tag, season_type in SEASON_TYPES.items():
            df = pd.read_csv(raw / f"{level}_{season}_{tag}.csv", dtype={"GAME_ID": str})
            df["season"] = season
            df["season_type"] = season_type
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main(raw_dir, db_path):
    raw = pathlib.Path(raw_dir)

    teams = pd.read_csv(raw / "teams_static.csv")
    teams = teams.rename(columns={"id": "team_id"})
    division_of = {abbr: (conf, div) for div, (conf, abbrs) in DIVISIONS.items() for abbr in abbrs}
    missing = sorted(set(teams.abbreviation) - set(division_of))
    if missing:
        raise SystemExit(f"No division for: {missing}")
    teams["conference"] = teams.abbreviation.map(lambda a: division_of[a][0])
    teams["division"] = teams.abbreviation.map(lambda a: division_of[a][1])
    teams = teams[["team_id", "abbreviation", "full_name", "nickname", "city", "state",
                   "year_founded", "conference", "division"]]

    # home team and arena come from the schedules
    sched = pd.concat([pd.read_csv(raw / f"schedule_{s}.csv", dtype={"game_id": str}) for s in SEASONS])
    sched["city_state"] = list(zip(sched.arena_city, sched.arena_state.fillna("")))
    usual = sched.groupby("home_team_id").city_state.agg(lambda v: v.mode().iloc[0])
    home_city = sched.home_team_id.map(usual)
    # neutral site = different city and different state/country than the home arena
    # (so renamed arenas and the Spurs' games in Austin don't count)
    sched["neutral_site"] = [int(c != u[0] and s != u[1]) for c, s, u in
                             zip(sched.arena_city, sched.arena_state.fillna(""), home_city)]
    official_home = dict(zip(sched.game_id, sched.home_team_id))
    neutral_ids = set(sched.game_id[sched.neutral_site == 1])

    tlog = load_logs(raw, "team")
    logged_home = tlog.MATCHUP.str.contains(" vs. ", regex=False).astype(int)
    if tlog.GAME_ID.map(official_home).isna().any():
        raise SystemExit("Some logged games are missing from the schedules")
    tlog["is_home"] = (tlog.TEAM_ID == tlog.GAME_ID.map(official_home)).astype(int)
    single_vs = tlog.groupby("GAME_ID").MATCHUP.transform(lambda m: m.str.contains(" vs. ", regex=False).sum() == 1)
    disagree = ((tlog.is_home != logged_home) & single_vs).sum()
    if disagree:
        raise SystemExit(f"{disagree} rows where the schedule's home team differs from the game log")
    per_game = tlog.groupby("GAME_ID").is_home.agg(["sum", "count"])
    bad = per_game[(per_game["sum"] != 1) | (per_game["count"] != 2)]
    if len(bad):
        raise SystemExit(f"{len(bad)} games without exactly one home and one away team")

    home = tlog[tlog.is_home == 1].set_index("GAME_ID")
    away = tlog[tlog.is_home == 0].set_index("GAME_ID")
    games = pd.DataFrame({
        "game_id": home.index,
        "season": home.season.values,
        "season_type": home.season_type.values,
        "game_date": pd.to_datetime(home.GAME_DATE).dt.strftime("%Y-%m-%d").values,
        "home_team_id": home.TEAM_ID.values,
        "away_team_id": away.loc[home.index, "TEAM_ID"].values,
        "home_points": home.PTS.values,
        "away_points": away.loc[home.index, "PTS"].values,
        "neutral_site": home.index.isin(neutral_ids).astype(int),
    }).sort_values(["game_date", "game_id"])

    tgs = tlog.rename(columns=STAT_COLS)
    tgs["game_id"] = tgs.GAME_ID
    tgs["team_id"] = tgs.TEAM_ID
    tgs["won"] = (tgs.WL == "W").astype(int)
    tgs = tgs[["game_id", "team_id", "is_home", "won"] + list(STAT_COLS.values())]

    plog = load_logs(raw, "player")
    pgs = plog.rename(columns=STAT_COLS)
    pgs["game_id"] = pgs.GAME_ID
    pgs["player_id"] = pgs.PLAYER_ID
    pgs["team_id"] = pgs.TEAM_ID
    pgs["minutes"] = pd.to_numeric(pgs.MIN, errors="coerce").round().astype("Int64")
    pgs = pgs[["game_id", "player_id", "team_id", "minutes", "points", "reb", "ast", "stl",
               "blk", "tov", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
               "pf", "plus_minus"]]
    dupes = pgs.duplicated(["game_id", "player_id"]).sum()
    if dupes:
        raise SystemExit(f"{dupes} duplicate player-game rows")

    static = pd.read_csv(raw / "players_static.csv").rename(columns={"id": "player_id"})
    seen = plog.drop_duplicates("PLAYER_ID")[["PLAYER_ID", "PLAYER_NAME"]]
    players = seen.merge(static, left_on="PLAYER_ID", right_on="player_id", how="left")
    players["player_id"] = players.PLAYER_ID
    players["full_name"] = players.full_name.fillna(players.PLAYER_NAME)
    split = players.PLAYER_NAME.str.split(" ", n=1, expand=True)
    players["first_name"] = players.first_name.fillna(split[0])
    players["last_name"] = players.last_name.fillna(split[1])
    players = players[["player_id", "full_name", "first_name", "last_name"]].sort_values("player_id")

    path = pathlib.Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(DDL)
    teams.to_sql("teams", con, if_exists="append", index=False)
    players.to_sql("players", con, if_exists="append", index=False)
    games.to_sql("games", con, if_exists="append", index=False)
    tgs.to_sql("team_game_stats", con, if_exists="append", index=False)
    pgs.to_sql("player_game_stats", con, if_exists="append", index=False)
    con.commit()
    for table in ["teams", "players", "games", "team_game_stats", "player_game_stats"]:
        print(table, con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], "rows")
    print(con.execute("SELECT season, season_type, COUNT(*) FROM games GROUP BY 1, 2").fetchall())
    con.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
