"""Build the flights database from the BTS on-time monthly files (2025, Florida airports).

Usage: python src/build_flights.py data/raw/bts data/raw/bts_lookup data/db/flights.db
"""
import pathlib
import sqlite3
import sys
import zipfile

import pandas as pd

USE = {
    "FlightDate": "flight_date", "DayOfWeek": "day_of_week",
    "Reporting_Airline": "carrier_code", "Flight_Number_Reporting_Airline": "flight_number",
    "Tail_Number": "tail_number", "Origin": "origin", "Dest": "dest",
    "CRSDepTime": "sched_dep_time", "DepTime": "dep_time", "DepDelay": "dep_delay",
    "TaxiOut": "taxi_out", "TaxiIn": "taxi_in",
    "CRSArrTime": "sched_arr_time", "ArrTime": "arr_time", "ArrDelay": "arr_delay",
    "ArrDel15": "arr_delayed_15", "Cancelled": "cancelled", "CancellationCode": "cancellation_code",
    "Diverted": "diverted", "AirTime": "air_time", "Distance": "distance",
    "CarrierDelay": "carrier_delay", "WeatherDelay": "weather_delay", "NASDelay": "nas_delay",
    "SecurityDelay": "security_delay", "LateAircraftDelay": "late_aircraft_delay",
}
EXTRA = ["OriginState", "OriginStateName", "DestState", "DestStateName"]
TEXT_COLS = ["Tail_Number", "CRSDepTime", "DepTime", "CRSArrTime", "ArrTime", "CancellationCode",
             "Reporting_Airline", "Origin", "Dest"] + EXTRA

DDL = """
CREATE TABLE airlines (
  carrier_code TEXT PRIMARY KEY,  -- two-character code, e.g. 'DL', 'WN', 'B6'
  airline_name TEXT NOT NULL      -- e.g. 'Delta Air Lines Inc.', 'Southwest Airlines Co.'
);
CREATE TABLE airports (
  airport_code TEXT PRIMARY KEY,  -- three-letter code, e.g. 'MCO'
  airport_name TEXT NOT NULL,     -- e.g. 'Orlando International'
  city TEXT NOT NULL,             -- e.g. 'Orlando'
  state_code TEXT NOT NULL,       -- e.g. 'FL'
  state_name TEXT NOT NULL        -- e.g. 'Florida'
);
CREATE TABLE cancellation_reasons (
  code TEXT PRIMARY KEY,          -- 'A', 'B', 'C' or 'D'
  reason TEXT NOT NULL            -- 'Carrier', 'Weather', 'National Air System', 'Security'
);
CREATE TABLE flights (            -- one row per scheduled 2025 domestic flight to or from a Florida airport
  flight_id INTEGER PRIMARY KEY,
  flight_date TEXT NOT NULL,      -- YYYY-MM-DD
  day_of_week INTEGER NOT NULL,   -- 1 = Monday ... 7 = Sunday
  carrier_code TEXT NOT NULL REFERENCES airlines(carrier_code),
  flight_number INTEGER NOT NULL,
  tail_number TEXT,               -- aircraft registration, e.g. 'N104NN'
  origin TEXT NOT NULL REFERENCES airports(airport_code),
  dest TEXT NOT NULL REFERENCES airports(airport_code),
  sched_dep_time TEXT,            -- scheduled departure, local time as 'HHMM', e.g. '0659'
  dep_time TEXT,                  -- actual departure, local 'HHMM'; NULL if cancelled before departure
  dep_delay REAL,                 -- minutes late leaving the gate (negative = early); NULL if cancelled
  taxi_out REAL,                  -- minutes
  taxi_in REAL,                   -- minutes
  sched_arr_time TEXT,            -- scheduled arrival, local 'HHMM'
  arr_time TEXT,                  -- actual arrival, local 'HHMM'
  arr_delay REAL,                 -- minutes late arriving (negative = early); NULL if cancelled or diverted
  arr_delayed_15 INTEGER,         -- 1 if arrived 15+ minutes late, 0 if not; NULL if cancelled or diverted
  cancelled INTEGER NOT NULL,     -- 1 cancelled, 0 not
  cancellation_code TEXT REFERENCES cancellation_reasons(code),  -- NULL unless cancelled
  diverted INTEGER NOT NULL,      -- 1 diverted, 0 not
  air_time REAL,                  -- minutes in the air
  distance REAL NOT NULL,         -- miles
  carrier_delay REAL,             -- minutes of arrival delay caused by the airline; recorded only when arr_delay >= 15
  weather_delay REAL,             -- minutes caused by weather; recorded only when arr_delay >= 15
  nas_delay REAL,                 -- minutes caused by the National Air System; recorded only when arr_delay >= 15
  security_delay REAL,            -- minutes caused by security; recorded only when arr_delay >= 15
  late_aircraft_delay REAL        -- minutes caused by a late incoming aircraft; recorded only when arr_delay >= 15
);
CREATE INDEX idx_flights_origin ON flights(origin);
CREATE INDEX idx_flights_dest ON flights(dest);
CREATE INDEX idx_flights_carrier ON flights(carrier_code);
CREATE INDEX idx_flights_date ON flights(flight_date);
"""

REASONS = [("A", "Carrier"), ("B", "Weather"), ("C", "National Air System"), ("D", "Security")]


def read_month(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=list(USE) + EXTRA,
                             dtype={c: str for c in TEXT_COLS}, low_memory=False)
    return df[(df.OriginState == "FL") | (df.DestState == "FL")]


def main(bts_dir, lookup_dir, db_path):
    months = sorted(pathlib.Path(bts_dir).glob("ontime_2025_*.zip"))
    if len(months) != 12:
        raise SystemExit(f"Expected 12 monthly files, found {len(months)}")
    frames = []
    for path in months:
        df = read_month(path)
        print(f"{path.name}: {len(df)} Florida flights")
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)

    flights = raw[list(USE)].rename(columns=USE)
    for col in ["arr_delayed_15", "cancelled", "diverted"]:
        flights[col] = pd.to_numeric(flights[col]).astype("Int64")
    flights["cancellation_code"] = flights.cancellation_code.where(flights.cancellation_code.str.strip() != "", None)
    flights = flights.sort_values(["flight_date", "sched_dep_time", "carrier_code", "flight_number"])
    flights.insert(0, "flight_id", range(1, len(flights) + 1))

    carriers = pd.read_csv(pathlib.Path(lookup_dir) / "L_UNIQUE_CARRIERS.csv", dtype=str)
    airlines = carriers[carriers.Code.isin(flights.carrier_code.unique())]
    airlines = airlines.rename(columns={"Code": "carrier_code", "Description": "airline_name"})
    if len(airlines) != flights.carrier_code.nunique():
        raise SystemExit("Some carrier codes have no name in L_UNIQUE_CARRIERS")

    # L_AIRPORT.csv has one Latin-1 line (an airport in Panama)
    ap = pd.read_csv(pathlib.Path(lookup_dir) / "L_AIRPORT.csv", dtype=str, encoding="latin-1")
    codes = set(flights.origin) | set(flights.dest)
    ap = ap[ap.Code.isin(codes)].copy()
    place, name = ap.Description.str.split(": ", n=1).str[0], ap.Description.str.split(": ", n=1).str[1]
    ap["airport_name"] = name
    ap["city"] = place.str.rsplit(", ", n=1).str[0]
    states = pd.concat([
        raw[["Origin", "OriginState", "OriginStateName"]].set_axis(["code", "state_code", "state_name"], axis=1),
        raw[["Dest", "DestState", "DestStateName"]].set_axis(["code", "state_code", "state_name"], axis=1),
    ]).drop_duplicates("code")
    airports = ap.rename(columns={"Code": "airport_code"}).merge(states, left_on="airport_code", right_on="code")
    airports = airports[["airport_code", "airport_name", "city", "state_code", "state_name"]]
    if len(airports) != len(codes):
        raise SystemExit("Some airport codes have no name in L_AIRPORT")

    path = pathlib.Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(DDL)
    airlines.to_sql("airlines", con, if_exists="append", index=False)
    airports.to_sql("airports", con, if_exists="append", index=False)
    con.executemany("INSERT INTO cancellation_reasons VALUES (?, ?)", REASONS)
    flights.to_sql("flights", con, if_exists="append", index=False, chunksize=50000)
    con.commit()
    con.execute("VACUUM")
    for table in ["airlines", "airports", "cancellation_reasons", "flights"]:
        print(table, con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], "rows")
    con.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
