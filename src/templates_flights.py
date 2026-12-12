"""Question patterns for the flights database (2025 flights to or from Florida)."""
from tmpl_base import MONTHS, Template, pick

DB = "flights"

# Names used in the questions. The database has official names like
# 'United Air Lines Inc.', so queries need to map them to carrier codes.
AIRLINE_NAMES = {
    "AA": "American Airlines", "WN": "Southwest Airlines", "DL": "Delta Air Lines",
    "B6": "JetBlue", "UA": "United Airlines", "NK": "Spirit Airlines", "G4": "Allegiant Air",
    "F9": "Frontier Airlines", "MQ": "Envoy Air", "OH": "PSA Airlines", "YX": "Republic Airline",
    "AS": "Alaska Airlines", "OO": "SkyWest Airlines",
}


def pools(con):
    q = lambda sql: con.execute(sql).fetchall()
    names = dict(q("SELECT airport_code, airport_name FROM airports"))
    big = [r[0] for r in q("""SELECT f.origin FROM flights f JOIN airports p ON p.airport_code = f.origin
                              WHERE p.state_code = 'FL' GROUP BY f.origin HAVING COUNT(*) >= 15000""")]
    bigset = set(big)
    airline_airport = [dict(o=o, o_name=names[o], c=c, airline=AIRLINE_NAMES[c])
                       for o, c in q("""SELECT origin, carrier_code FROM flights GROUP BY origin, carrier_code
                                        HAVING COUNT(*) >= 1000""") if o in bigset]
    routes = [dict(o=o, o_name=names[o], d=d, d_name=names[d])
              for o, d in q("SELECT origin, dest FROM flights GROUP BY origin, dest HAVING COUNT(*) >= 700")
              if o in bigset]
    by_route = {}
    for o, d, c in q("SELECT origin, dest, carrier_code FROM flights GROUP BY 1, 2, 3 HAVING COUNT(*) >= 200"):
        if o in bigset:
            by_route.setdefault((o, d), []).append(c)
    route_pairs = [dict(o=o, o_name=names[o], d=d, d_name=names[d], cs=sorted(cs))
                   for (o, d), cs in by_route.items() if len(cs) >= 2]
    states = [dict(o=o, o_name=names[o], state=s)
              for o, s in q("""SELECT f.origin, p.state_name FROM flights f JOIN airports p ON p.airport_code = f.dest
                               GROUP BY f.origin, p.state_name HAVING COUNT(*) >= 500""")
              if o in bigset and s != "Florida"]
    carriers = [dict(c=c, airline=AIRLINE_NAMES[c])
                for (c,) in q("SELECT carrier_code FROM flights GROUP BY carrier_code HAVING COUNT(*) >= 5000")]
    return dict(big=[dict(o=o, o_name=names[o]) for o in big], airline_airport=airline_airport,
                routes=routes, route_pairs=route_pairs, states=states, carriers=carriers,
                arrivals=[dict(d=o, d_name=names[o]) for o in big])


def month(r):
    i = r.randrange(12)
    return dict(mm=f"{i + 1:02d}", month=MONTHS[i])


def take(P, r, pool, **extra):
    x = pick(r, P[pool])
    if x is None:
        return None
    out = {k: v for k, v in x.items() if k != "cs"}
    out.update(extra)
    return out


def direction(r):
    return dict(zip(("dir", "dir_word"), pick(r, [("DESC", "highest"), ("ASC", "lowest")])))


TEMPLATES = [
    Template(
        "fl_route_count", DB,
        ["How many flights were scheduled from {o_name} ({o}) to {d_name} ({d}) in 2025, including cancelled ones?",
         "In 2025, how many scheduled flights, cancelled ones included, were there on the {o} to {d} route?"],
        "SELECT COUNT(*) FROM flights WHERE origin = '{o}' AND dest = '{d}'",
        lambda P, r: take(P, r, "routes"), precision=0, tags=("count", "filter")),
    Template(
        "fl_avg_dep_delay_airline", DB,
        ["What was the average departure delay, in minutes, of {airline} flights leaving {o_name} ({o}) in 2025, excluding cancelled flights? Round to 1 decimal place.",
         "Excluding cancellations, how many minutes late on average did {airline} flights depart from {o} in 2025? Round to one decimal."],
        "SELECT ROUND(AVG(dep_delay), 1) FROM flights WHERE carrier_code = '{c}' AND origin = '{o}' AND cancelled = 0",
        lambda P, r: take(P, r, "airline_airport"), precision=1, tags=("avg", "name_to_code")),
    Template(
        "fl_cancel_count_month", DB,
        ["How many flights departing {o_name} ({o}) were cancelled in {month} 2025?",
         "Count the cancelled departures from {o} during {month} 2025."],
        "SELECT COUNT(*) FROM flights WHERE origin = '{o}' AND cancelled = 1 AND strftime('%m', flight_date) = '{mm}'",
        lambda P, r: take(P, r, "big", **month(r)), precision=0, nonzero=True, tags=("count", "date")),
    Template(
        "fl_cancel_rate_airline", DB,
        ["What percentage of scheduled {airline} departures from {o_name} ({o}) were cancelled in 2025? Give the percentage rounded to 2 decimal places.",
         "For {airline} flights scheduled out of {o} in 2025, what share were cancelled? Answer as a percentage with 2 decimals."],
        "SELECT ROUND(100.0 * SUM(cancelled) / COUNT(*), 2) FROM flights WHERE carrier_code = '{c}' AND origin = '{o}'",
        lambda P, r: take(P, r, "airline_airport"), precision=2, nonzero=True, tags=("ratio", "name_to_code")),
    Template(
        "fl_late_arrival_pct", DB,
        ["Of the flights that arrived at {d_name} ({d}) in {month} 2025, not counting cancelled or diverted flights, what percentage arrived 15 or more minutes late? Round to 1 decimal.",
         "What share of {month} 2025 arrivals into {d} were at least 15 minutes late, counting only flights that were not cancelled or diverted? Answer as a percentage with one decimal."],
        "SELECT ROUND(100.0 * SUM(arr_delayed_15) / COUNT(*), 1) FROM flights WHERE dest = '{d}' AND strftime('%m', flight_date) = '{mm}' AND cancelled = 0 AND diverted = 0",
        lambda P, r: take(P, r, "arrivals", **month(r)), precision=1, tags=("ratio", "date")),
    Template(
        "fl_max_arr_delay_route", DB,
        ["What was the longest arrival delay, in minutes, of any flight from {o} to {d} in 2025?",
         "On the {o_name} to {d_name} route, what was the worst arrival delay in minutes during 2025?"],
        "SELECT MAX(arr_delay) FROM flights WHERE origin = '{o}' AND dest = '{d}'",
        lambda P, r: take(P, r, "routes"), precision=0, tags=("max", "filter")),
    Template(
        "fl_avg_distance_airline", DB,
        ["What is the average distance, in miles, of all {airline} flights scheduled out of {o_name} ({o}) in 2025? Round to 1 decimal.",
         "Across every {airline} flight scheduled from {o} in 2025, what was the average route distance in miles? Give one decimal."],
        "SELECT ROUND(AVG(distance), 1) FROM flights WHERE carrier_code = '{c}' AND origin = '{o}'",
        lambda P, r: take(P, r, "airline_airport"), precision=1, tags=("avg", "name_to_code")),
    Template(
        "fl_weather_delay_sum", DB,
        ["How many total minutes of weather delay were recorded for flights arriving at {d_name} ({d}) in {month} 2025?",
         "Add up the weather-delay minutes for all {month} 2025 arrivals into {d}. What is the total?"],
        "SELECT SUM(weather_delay) FROM flights WHERE dest = '{d}' AND strftime('%m', flight_date) = '{mm}'",
        lambda P, r: take(P, r, "arrivals", **month(r)), precision=0, nonzero=True, tags=("sum", "date", "null")),
    Template(
        "fl_top_airline_dep_delay", DB,
        ["Considering only flights that were not cancelled, which airline had the {dir_word} average departure delay at {o_name} ({o}) in 2025, among airlines with at least {n} such departures there? Give the airline's name.",
         "Among airlines with {n} or more non-cancelled departures from {o} in 2025, which one had the {dir_word} average departure delay? Name the airline."],
        """SELECT a.airline_name FROM flights f JOIN airlines a ON a.carrier_code = f.carrier_code
WHERE f.origin = '{o}' AND f.cancelled = 0 GROUP BY f.carrier_code HAVING COUNT(*) >= {n}
ORDER BY AVG(f.dep_delay) {dir} LIMIT 1""",
        lambda P, r: take(P, r, "big", n=pick(r, [300, 1000, 3000]), **direction(r)),
        tie_sql="SELECT AVG(dep_delay) FROM flights WHERE origin = '{o}' AND cancelled = 0 GROUP BY carrier_code HAVING COUNT(*) >= {n} ORDER BY 1 {dir} LIMIT 2",
        tags=("group", "having", "join", "top1")),
    Template(
        "fl_top_dest_month", DB,
        ["Which destination airport received the most scheduled flights from {o_name} ({o}) in {month} 2025? Give the three-letter airport code.",
         "From {o}, what was the most common destination in {month} 2025 by number of scheduled flights? Answer with the airport code."],
        "SELECT dest FROM flights WHERE origin = '{o}' AND strftime('%m', flight_date) = '{mm}' GROUP BY dest ORDER BY COUNT(*) DESC LIMIT 1",
        lambda P, r: take(P, r, "big", **month(r)),
        tie_sql="SELECT COUNT(*) FROM flights WHERE origin = '{o}' AND strftime('%m', flight_date) = '{mm}' GROUP BY dest ORDER BY 1 DESC LIMIT 2",
        tags=("group", "date", "top1")),
    Template(
        "fl_worst_weekday_airline", DB,
        ["For {airline} flights departing {o_name} ({o}) in 2025, which day of the week had the highest average departure delay, ignoring cancelled flights? Answer with the day number, where 1 is Monday and 7 is Sunday.",
         "Ignoring cancelled flights, on which weekday did {airline} have its worst average departure delay out of {o} in 2025? Give its number (1 = Monday ... 7 = Sunday)."],
        "SELECT day_of_week FROM flights WHERE carrier_code = '{c}' AND origin = '{o}' AND cancelled = 0 GROUP BY day_of_week ORDER BY AVG(dep_delay) DESC LIMIT 1",
        lambda P, r: take(P, r, "airline_airport"),
        tie_sql="SELECT AVG(dep_delay) FROM flights WHERE carrier_code = '{c}' AND origin = '{o}' AND cancelled = 0 GROUP BY day_of_week ORDER BY 1 DESC LIMIT 2",
        precision=0, tags=("group", "top1", "name_to_code")),
    Template(
        "fl_month_most_cancel_airline", DB,
        ["In which month of 2025 did {airline} cancel the most departures from {o_name} ({o})? Answer with the month number (1-12).",
         "Which month in 2025 saw the highest number of cancelled {airline} flights out of {o}? Give the month as a number from 1 to 12."],
        """SELECT CAST(strftime('%m', flight_date) AS INTEGER) FROM flights
WHERE carrier_code = '{c}' AND origin = '{o}' AND cancelled = 1
GROUP BY strftime('%m', flight_date) ORDER BY COUNT(*) DESC LIMIT 1""",
        lambda P, r: take(P, r, "airline_airport"),
        tie_sql="SELECT COUNT(*) FROM flights WHERE carrier_code = '{c}' AND origin = '{o}' AND cancelled = 1 GROUP BY strftime('%m', flight_date) ORDER BY 1 DESC LIMIT 2",
        precision=0, tags=("group", "date", "top1", "name_to_code")),
    Template(
        "fl_distinct_airlines_route", DB,
        ["How many different airlines operated flights from {o} to {d} in 2025?",
         "In 2025, how many distinct carriers flew the {o_name} to {d_name} route?"],
        "SELECT COUNT(DISTINCT carrier_code) FROM flights WHERE origin = '{o}' AND dest = '{d}'",
        lambda P, r: take(P, r, "routes"), precision=0, tags=("count_distinct",)),
    Template(
        "fl_airlines_over_n_route", DB,
        ["Which airlines operated more than {n} scheduled flights from {o} to {d} in 2025? List the airline names.",
         "List the names of the airlines with over {n} scheduled flights on the {o_name} to {d_name} route in 2025."],
        """SELECT a.airline_name FROM flights f JOIN airlines a ON a.carrier_code = f.carrier_code
WHERE f.origin = '{o}' AND f.dest = '{d}' GROUP BY a.airline_name HAVING COUNT(*) > {n}""",
        lambda P, r: take(P, r, "routes", n=pick(r, [100, 300, 600])), max_rows=6,
        tags=("group", "having", "join", "list")),
    Template(
        "fl_fl_airport_cancel_rate", DB,
        ["Among Florida airports with at least {n} scheduled departures in {month} 2025, which had the {dir_word} percentage of departures cancelled? Give the airport code.",
         "Which Florida airport, with a minimum of {n} scheduled departures in {month} 2025, had the {dir_word} share of its departures cancelled? Answer with the code."],
        """SELECT f.origin FROM flights f JOIN airports p ON p.airport_code = f.origin
WHERE p.state_code = 'FL' AND strftime('%m', f.flight_date) = '{mm}'
GROUP BY f.origin HAVING COUNT(*) >= {n} ORDER BY 1.0 * SUM(f.cancelled) / COUNT(*) {dir} LIMIT 1""",
        lambda P, r: dict(n=pick(r, [300, 1000, 2500]), **month(r), **direction(r)),
        tie_sql="""SELECT 1.0 * SUM(f.cancelled) / COUNT(*) FROM flights f JOIN airports p ON p.airport_code = f.origin
WHERE p.state_code = 'FL' AND strftime('%m', f.flight_date) = '{mm}' GROUP BY f.origin HAVING COUNT(*) >= {n} ORDER BY 1 {dir} LIMIT 2""",
        tags=("group", "having", "ratio", "join", "top1")),
    Template(
        "fl_longest_taxi_out", DB,
        ["At {o_name} ({o}), which airline had the longest average taxi-out time in {month} 2025, among airlines with at least {n} scheduled departures there that month? Give the airline name.",
         "Among airlines with {n} or more scheduled departures from {o} in {month} 2025, whose flights spent the most time taxiing out on average? Name the airline."],
        """SELECT a.airline_name FROM flights f JOIN airlines a ON a.carrier_code = f.carrier_code
WHERE f.origin = '{o}' AND strftime('%m', f.flight_date) = '{mm}'
GROUP BY f.carrier_code HAVING COUNT(*) >= {n} ORDER BY AVG(f.taxi_out) DESC LIMIT 1""",
        lambda P, r: take(P, r, "big", n=pick(r, [100, 300]), **month(r)),
        tie_sql="SELECT AVG(taxi_out) FROM flights WHERE origin = '{o}' AND strftime('%m', flight_date) = '{mm}' GROUP BY carrier_code HAVING COUNT(*) >= {n} ORDER BY 1 DESC LIMIT 2",
        tags=("group", "having", "join", "date", "top1")),
    Template(
        "fl_early_departures", DB,
        ["How many flights were scheduled to depart {o_name} ({o}) before {hh}:00 a.m. local time in {month} 2025?",
         "In {month} 2025, how many {o} departures had a scheduled departure time earlier than {hh}:00 a.m. local time?"],
        "SELECT COUNT(*) FROM flights WHERE origin = '{o}' AND sched_dep_time < '{hhmm}' AND strftime('%m', flight_date) = '{mm}'",
        lambda P, r: (lambda h: take(P, r, "big", hh=h, hhmm=f"{h:02d}00", **month(r)))(pick(r, [6, 7, 8, 9])),
        precision=0, nonzero=True, tags=("count", "time_text", "date")),
    Template(
        "fl_weekend_arr_delay_route", DB,
        ["What was the average arrival delay, in minutes, for flights from {o} to {d} that flew on Saturdays or Sundays in 2025? Round to 1 decimal.",
         "On weekends (Saturday and Sunday), what was the mean arrival delay on the {o_name} to {d_name} route in 2025? Give one decimal place."],
        "SELECT ROUND(AVG(arr_delay), 1) FROM flights WHERE origin = '{o}' AND dest = '{d}' AND day_of_week IN (6, 7)",
        lambda P, r: take(P, r, "routes"), precision=1, tags=("avg", "filter")),
    Template(
        "fl_top_cancel_reason", DB,
        ["What was the most common cancellation reason for {airline} flights departing {o_name} ({o}) in 2025?",
         "Among cancelled {airline} departures from {o} in 2025, which cancellation reason appeared most often?"],
        """SELECT r.reason FROM flights f JOIN cancellation_reasons r ON r.code = f.cancellation_code
WHERE f.carrier_code = '{c}' AND f.origin = '{o}' GROUP BY r.reason ORDER BY COUNT(*) DESC LIMIT 1""",
        lambda P, r: take(P, r, "airline_airport"),
        tie_sql="SELECT COUNT(*) FROM flights WHERE carrier_code = '{c}' AND origin = '{o}' AND cancelled = 1 GROUP BY cancellation_code ORDER BY 1 DESC LIMIT 2",
        tags=("group", "join", "top1", "name_to_code")),
    Template(
        "fl_top3_dests", DB,
        ["What were the three most common destinations for flights scheduled out of {o_name} ({o}) in {month} 2025? List the airport codes from most to fewest flights.",
         "List the top 3 destination airport codes by number of scheduled flights from {o} in {month} 2025, in order."],
        "SELECT dest FROM flights WHERE origin = '{o}' AND strftime('%m', flight_date) = '{mm}' GROUP BY dest ORDER BY COUNT(*) DESC LIMIT 3",
        lambda P, r: take(P, r, "big", **month(r)), ordered=True, min_rows=3,
        tie_sql="SELECT COUNT(*) FROM flights WHERE origin = '{o}' AND strftime('%m', flight_date) = '{mm}' GROUP BY dest ORDER BY 1 DESC LIMIT 4",
        tags=("group", "date", "ranked_list")),
    Template(
        "fl_busiest_tail", DB,
        ["Which aircraft, by tail number, made the most departures (not counting cancelled flights) from {o_name} ({o}) in {month} 2025?",
         "In {month} 2025, which tail number actually departed {o} the most times, excluding cancelled flights?"],
        """SELECT tail_number FROM flights WHERE origin = '{o}' AND strftime('%m', flight_date) = '{mm}'
AND cancelled = 0 AND tail_number IS NOT NULL GROUP BY tail_number ORDER BY COUNT(*) DESC LIMIT 1""",
        lambda P, r: take(P, r, "big", **month(r)),
        tie_sql="SELECT COUNT(*) FROM flights WHERE origin = '{o}' AND strftime('%m', flight_date) = '{mm}' AND cancelled = 0 AND tail_number IS NOT NULL GROUP BY tail_number ORDER BY 1 DESC LIMIT 2",
        tags=("group", "date", "top1")),
    Template(
        "fl_flights_to_state", DB,
        ["How many flights were scheduled from {o_name} ({o}) to airports in {state} in 2025?",
         "In 2025, how many scheduled flights left {o} for destinations in the state of {state}?"],
        "SELECT COUNT(*) FROM flights f JOIN airports p ON p.airport_code = f.dest WHERE f.origin = '{o}' AND p.state_name = '{state}'",
        lambda P, r: take(P, r, "states"), precision=0, tags=("count", "join")),
    Template(
        "fl_compare_airlines_route", DB,
        ["On the {o} to {d} route in 2025, which airline had the lower average arrival delay: {a1} or {a2}? Give the airline's name.",
         "Between {a1} and {a2}, whose flights from {o_name} to {d_name} arrived with the smaller average delay in 2025? Answer with the airline name."],
        """SELECT a.airline_name FROM flights f JOIN airlines a ON a.carrier_code = f.carrier_code
WHERE f.origin = '{o}' AND f.dest = '{d}' AND f.carrier_code IN ('{c1}', '{c2}')
GROUP BY a.airline_name ORDER BY AVG(f.arr_delay) ASC LIMIT 1""",
        lambda P, r: (lambda x: None if x is None else (lambda cs: dict(
            o=x["o"], o_name=x["o_name"], d=x["d"], d_name=x["d_name"], c1=cs[0], c2=cs[1],
            a1=AIRLINE_NAMES[cs[0]], a2=AIRLINE_NAMES[cs[1]]))(r.sample(x["cs"], 2)))(pick(r, P["route_pairs"])),
        tie_sql="SELECT AVG(arr_delay) FROM flights WHERE origin = '{o}' AND dest = '{d}' AND carrier_code IN ('{c1}', '{c2}') GROUP BY carrier_code ORDER BY 1 ASC LIMIT 2",
        tags=("group", "join", "top1", "name_to_code")),
    Template(
        "fl_total_distance_fl", DB,
        ["What was the total distance, in miles, flown by {airline} flights departing Florida airports in {month} 2025? Count only flights that were not cancelled.",
         "Summing over all non-cancelled {airline} departures from any Florida airport in {month} 2025, how many miles were flown?"],
        """SELECT SUM(f.distance) FROM flights f JOIN airports p ON p.airport_code = f.origin
WHERE p.state_code = 'FL' AND f.carrier_code = '{c}' AND f.cancelled = 0 AND strftime('%m', f.flight_date) = '{mm}'""",
        lambda P, r: take(P, r, "carriers", **month(r)), precision=0, nonzero=True,
        tags=("sum", "join", "date", "name_to_code")),
    Template(
        "fl_date_most_cancel", DB,
        ["On which date in 2025 did {airline} cancel the most departures from {o_name} ({o})? Answer in YYYY-MM-DD format.",
         "Which single day of 2025 had the highest number of cancelled {airline} flights out of {o}? Give the date as YYYY-MM-DD."],
        "SELECT flight_date FROM flights WHERE carrier_code = '{c}' AND origin = '{o}' AND cancelled = 1 GROUP BY flight_date ORDER BY COUNT(*) DESC LIMIT 1",
        lambda P, r: take(P, r, "airline_airport"),
        tie_sql="SELECT COUNT(*) FROM flights WHERE carrier_code = '{c}' AND origin = '{o}' AND cancelled = 1 GROUP BY flight_date ORDER BY 1 DESC LIMIT 2",
        tags=("group", "top1", "name_to_code")),
    Template(
        "fl_diverted_route", DB,
        ["How many flights from {o} to {d} were diverted in 2025?",
         "In 2025, how many {o_name} to {d_name} flights ended up diverted to another airport?"],
        "SELECT COUNT(*) FROM flights WHERE origin = '{o}' AND dest = '{d}' AND diverted = 1",
        lambda P, r: take(P, r, "routes"), precision=0, nonzero=True, tags=("count", "filter")),
    Template(
        "fl_early_departure_share", DB,
        ["What percentage of {airline} flights from {o_name} ({o}) in 2025 left the gate early, meaning a negative departure delay? Use only flights with a recorded departure delay and round to 1 decimal.",
         "Among {airline} departures from {o} in 2025 that have a recorded departure delay, what percentage left ahead of schedule? Give one decimal."],
        "SELECT ROUND(100.0 * SUM(CASE WHEN dep_delay < 0 THEN 1 ELSE 0 END) / COUNT(dep_delay), 1) FROM flights WHERE carrier_code = '{c}' AND origin = '{o}'",
        lambda P, r: take(P, r, "airline_airport"), precision=1, tags=("ratio", "null", "name_to_code")),
    Template(
        "fl_busiest_airline_month", DB,
        ["Which airline operated the most scheduled flights out of {o_name} ({o}) in {month} 2025? Give its name.",
         "In {month} 2025, which carrier had the largest number of scheduled departures from {o}? Answer with the airline's name."],
        """SELECT a.airline_name FROM flights f JOIN airlines a ON a.carrier_code = f.carrier_code
WHERE f.origin = '{o}' AND strftime('%m', f.flight_date) = '{mm}' GROUP BY f.carrier_code ORDER BY COUNT(*) DESC LIMIT 1""",
        lambda P, r: take(P, r, "big", **month(r)),
        tie_sql="SELECT COUNT(*) FROM flights WHERE origin = '{o}' AND strftime('%m', flight_date) = '{mm}' GROUP BY carrier_code ORDER BY 1 DESC LIMIT 2",
        tags=("group", "join", "date", "top1")),
]
