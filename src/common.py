"""Database paths, schema text, a read-only query runner and the result matching rule."""
import itertools
import pathlib
import re
import sqlite3
import time
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

ROOT = pathlib.Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "data" / "db"
DBS = {"flights": DB_DIR / "flights.db", "nba": DB_DIR / "nba.db", "movies": DB_DIR / "movies.db"}

DB_TITLES = {
    "flights": "U.S. domestic flights to or from Florida airports in 2025 (Bureau of Transportation Statistics)",
    "nba": "NBA games and box scores, seasons 2023-24 to 2025-26 (stats.nba.com)",
    "movies": "IMDb feature films with at least 10,000 user ratings, with genres and credits (IMDb datasets)",
}


def connect_ro(db):
    """Open a database read-only."""
    path = DBS.get(db, db)
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)


def schema_text(db, sample_rows=3):
    """CREATE TABLE statements plus a few example rows per table."""
    con = connect_ro(db)
    parts = []
    tables = con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY rowid").fetchall()
    for name, sql in tables:
        parts.append(sql.strip() + ";")
        cur = con.execute(f'SELECT * FROM "{name}" LIMIT {int(sample_rows)}')
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        lines = [" | ".join(cols)] + [" | ".join("NULL" if v is None else str(v) for v in r) for r in rows]
        parts.append(f"/* {len(rows)} example rows from {name}:\n" + "\n".join(lines) + "\n*/")
    con.close()
    return "\n\n".join(parts)


def run_sql(db, sql, timeout=5.0, max_rows=5000):
    """Run a query read-only with a time limit. Returns a dict (status, columns, rows, ...)."""
    con = connect_ro(db)
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20000)
    start = time.monotonic()
    out = {"status": "ok", "error": None, "columns": [], "rows": [], "n_rows": 0, "truncated": False}
    try:
        cur = con.execute(sql)
        out["columns"] = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(max_rows + 1)
        out["truncated"] = len(rows) > max_rows
        out["rows"] = [list(r) for r in rows[:max_rows]]
        out["n_rows"] = len(out["rows"])
    except sqlite3.OperationalError as exc:
        out["status"] = "timeout" if "interrupted" in str(exc) else "error"
        out["error"] = str(exc)
    except Exception as exc:  # e.g. more than one statement, bad parameter use
        out["status"] = "error"
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        out["seconds"] = round(time.monotonic() - start, 4)
        con.close()
    return out


_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def _norm(value, precision):
    """Normalize one cell: round numbers, trim and lower-case text."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not _NUMBER.match(text):
            return text.lower()
        value = float(text)
    if isinstance(value, (int, float)):
        exact = Decimal(repr(float(value))).quantize(Decimal(10) ** -(precision + 4), ROUND_HALF_UP)
        return float(exact.quantize(Decimal(10) ** -precision, ROUND_HALF_UP))
    return str(value)


def _with_joined_names(rows):
    """Add columns that join neighboring text columns, e.g. 'Donovan' + 'Mitchell'."""
    text_cols = [i for i, v in enumerate(rows[0]) if isinstance(v, str)]
    pairs = [(a, b) for a, b in zip(text_cols, text_cols[1:]) if b == a + 1]
    return [list(r) + [f"{r[a]} {r[b]}" for a, b in pairs] for r in rows], bool(pairs)


def results_match(gold_rows, pred_rows, precision=2, ordered=False, max_cols=10, join_names=True):
    """Check if the predicted result contains the gold answer.

    Same number of rows, every gold column present (extra columns are fine), numbers
    rounded to `precision`, row order only checked when `ordered` is set.
    """
    if len(gold_rows) != len(pred_rows):
        return False
    if not gold_rows:
        return True
    k, m = len(gold_rows[0]), len(pred_rows[0])
    if m < k or m > max_cols:
        return False
    gold = [tuple(_norm(v, precision) for v in r) for r in gold_rows]
    gold_count = None if ordered else Counter(gold)
    for cols in itertools.permutations(range(m), k):
        pred = [tuple(_norm(r[i], precision) for i in cols) for r in pred_rows]
        if (pred == gold) if ordered else (Counter(pred) == gold_count):
            return True
    if join_names and m > 1:
        joined, any_pairs = _with_joined_names(pred_rows)
        if any_pairs:
            return results_match(gold_rows, joined, precision, ordered, max_cols + m, join_names=False)
    return False
