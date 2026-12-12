"""Download NBA game logs for 2023-24 to 2025-26 with nba_api.

Usage: python src/download_nba.py data/raw/nba
"""
import pathlib
import sys
import time

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog, scheduleleaguev2
from nba_api.stats.static import players, teams

SEASONS = ["2023-24", "2024-25", "2025-26"]
SEASON_TYPES = {"Regular Season": "regular", "Playoffs": "playoffs"}
LEVELS = {"T": "team", "P": "player"}


def fetch(season, season_type, level):
    for attempt in range(4):
        try:
            endpoint = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star=season_type,
                player_or_team_abbreviation=level,
                timeout=60,
            )
            return endpoint.get_data_frames()[0]
        except Exception as exc:  # network hiccups or rate limiting
            wait = 5 * (attempt + 1)
            print(f"  retry {attempt + 1} after {type(exc).__name__}; waiting {wait}s")
            time.sleep(wait)
    raise SystemExit(f"Giving up on {season} {season_type} {level}")


def main(out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(teams.get_teams()).to_csv(out / "teams_static.csv", index=False)
    pd.DataFrame(players.get_players()).to_csv(out / "players_static.csv", index=False)
    for season in SEASONS:
        for season_type, tag in SEASON_TYPES.items():
            for level, name in LEVELS.items():
                path = out / f"{name}_{season}_{tag}.csv"
                if path.exists():
                    print(f"{path.name}: already downloaded")
                    continue
                df = fetch(season, season_type, level)
                df.to_csv(path, index=False)
                print(f"{path.name}: {len(df)} rows")
                time.sleep(1.5)
    fetch_schedules(out)


def fetch_schedules(out):
    """Schedules give the real home team and arena (game logs can get neutral site games wrong)."""
    for season in SEASONS:
        path = out / f"schedule_{season}.csv"
        if path.exists():
            print(f"{path.name}: already downloaded")
            continue
        data = scheduleleaguev2.ScheduleLeagueV2(season=season, timeout=90).get_dict()
        games = [g for day in data["leagueSchedule"]["gameDates"] for g in day["games"]]
        rows = [{
            "game_id": g["gameId"], "home_team_id": g["homeTeam"]["teamId"],
            "away_team_id": g["awayTeam"]["teamId"], "arena_name": g["arenaName"],
            "arena_city": g["arenaCity"], "arena_state": g["arenaState"],
        } for g in games if g["gameId"][:3] in ("002", "004")]  # regular season, playoffs
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"{path.name}: {len(rows)} games")
        time.sleep(1.5)


if __name__ == "__main__":
    main(sys.argv[1])
