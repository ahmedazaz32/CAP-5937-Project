"""Compute the 54 features of every candidate query.

Usage: python src/features.py results/labels/qwen2.5-coder-3b.jsonl results/features/qwen2.5-coder-3b.csv

Groups: exe_ (how the query ran), agr_ (agreement with the other candidates),
qs_ (question vs SQL) and sql_ (shape of the query). None of them use the gold answer.
"""
import bisect
import json
import math
import pathlib
import pickle
import re
import sys
from collections import Counter, defaultdict

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT, connect_ro  # noqa: E402

CACHE = ROOT / "results" / "tmp" / "db_values.pkl"
MAX_DISTINCT = 300_000

STOP = {"which", "what", "who", "how", "in", "on", "of", "the", "for", "among", "during", "when", "where",
        "excluding", "including", "count", "list", "give", "name", "add", "of", "and", "a", "an", "is", "was",
        "were", "are", "did", "do", "does", "with", "by", "from", "to", "at", "round", "answer", "using",
        "considering", "counting", "only", "all", "each", "every", "between", "across", "over", "as", "if",
        "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
        "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "regular", "season", "playoffs", "imdb"}

INTENTS = {  # (question pattern, SQL pattern)
    "avg": (r"\baverage|\bmean\b|per game|\bon average", r"\bAVG\s*\("),
    "count": (r"\bhow many\b|\bnumber of\b|\bcount\b", r"\bCOUNT\s*\("),
    "sum": (r"\btotal\b|\bsum\b|\badd up\b|\bcombined\b", r"\bSUM\s*\("),
    "pct": (r"\bpercent|\bpercentage\b|\bshare\b|\brate\b|%", r"/|\*\s*100|100(\.0)?\s*\*"),
    "distinct": (r"\bdistinct\b|\bdifferent\b|\bunique\b", r"\bDISTINCT\b"),
    # "at most", "at least", "top-billed" etc. are limits, not most/least questions
    "most": (r"(?<!\bat )\bmost\b|\bhighest\b|\blargest\b|\blongest\b|\bbest\b|\btop\b(?!-billed)"
             r"|\bmaximum\b(?!\s+of)|\bbiggest\b|\bgreatest\b",
             r"\bDESC\b|\bMAX\s*\("),
    "least": (r"\bfewest\b|\blowest\b|(?<!\bat )\bleast\b|\bsmallest\b|\bshortest\b|\bearliest\b"
              r"|\bminimum\b(?!\s+of)|\bfirst\b",
              r"\bASC\b|\bMIN\s*\(|ORDER BY(?:(?!DESC).)*$"),
}


def db_values(db):
    """Distinct lower-cased values of every text column (cached)."""
    cache = pickle.load(open(CACHE, "rb")) if CACHE.exists() else {}
    if db in cache:
        return cache[db]
    con = connect_ro(db)
    values = set()
    for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        for col in con.execute(f'PRAGMA table_info("{table}")').fetchall():
            name, ctype = col[1], (col[2] or "").upper()
            if "CHAR" in ctype or "TEXT" in ctype or ctype == "":
                rows = con.execute(f'SELECT DISTINCT "{name}" FROM "{table}" LIMIT {MAX_DISTINCT}').fetchall()
                values.update(str(v).lower() for (v,) in rows if v is not None)
    con.close()
    entry = (values, sorted(values))
    cache[db] = entry
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(cache, open(CACHE, "wb"))
    return entry


def literal_exists(lit, values, sorted_values):
    lit = lit.lower()
    if "%" not in lit and "_" not in lit:
        return lit in values
    core = lit.strip("%")
    if not core:
        return True
    if "%" in core or "_" in core:  # complicated pattern: only check its first fixed piece
        core = re.split(r"[%_]", core)[0]
        if not core:
            return True
    if not lit.startswith("%"):  # prefix pattern, e.g. '2025-10%'
        i = bisect.bisect_left(sorted_values, core)
        return i < len(sorted_values) and sorted_values[i].startswith(core)
    return any(core in v for v in sorted_values)


def name_runs(question):
    """Runs of capitalized words in the question, like team or player names."""
    words = re.findall(r"[A-Za-z][\w.'&-]*", question)
    runs, cur = [], []
    for i, w in enumerate(words):
        if w[0].isupper() and not (i == 0 and w.lower() in STOP):
            cur.append(w)
        else:
            if cur:
                runs.append(" ".join(cur))
            cur = []
    if cur:
        runs.append(" ".join(cur))
    return [r for r in runs if not all(w.lower() in STOP for w in r.split())]


def sql_features(sql):
    s = sql or ""
    up = s.upper()
    no_strings = re.sub(r"'(?:[^']|'')*'", "''", up)
    return {
        "sql_joins": len(re.findall(r"\bJOIN\b", no_strings)),
        "sql_group_by": int("GROUP BY" in no_strings),
        "sql_having": int("HAVING" in no_strings),
        "sql_order_by": int("ORDER BY" in no_strings),
        "sql_limit": int(bool(re.search(r"\bLIMIT\b", no_strings))),
        "sql_subqueries": max(0, len(re.findall(r"\bSELECT\b", no_strings)) - 1),
        "sql_distinct": int("DISTINCT" in no_strings),
        "sql_case": int(bool(re.search(r"\bCASE\b", no_strings))),
        "sql_like": int(bool(re.search(r"\bLIKE\b", no_strings))),
        "sql_select_star": int(bool(re.search(r"SELECT\s+\*", no_strings))),
        "sql_conditions": len(re.findall(r"\bAND\b|\bOR\b", no_strings)),
        "sql_length_log": math.log1p(len(re.findall(r"\w+|[^\s\w]", s))),
        "sql_int_div_risk": int("/" in no_strings and not re.search(r"CAST|\d\.\d|\*\s*1\.0|1\.0\s*\*", no_strings)),
    }


def question_sql_features(q, sql, values, sorted_values):
    text = q["question"]
    s = (sql or "").lower()
    out = {}
    nums = [n for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))]
    out["qs_has_numbers"] = int(bool(nums))
    out["qs_numbers_in_sql"] = sum(n in s for n in nums) / len(nums) if nums else 1.0
    runs = name_runs(text)
    out["qs_has_names"] = int(bool(runs))
    out["qs_names_in_sql"] = sum(r.lower() in s for r in runs) / len(runs) if runs else 1.0
    out["qs_name_words_in_sql"] = (sum(any(w.lower() in s for w in r.split()) for r in runs) / len(runs)) if runs else 1.0
    lits = [m.replace("''", "'") for m in re.findall(r"'((?:[^']|'')*)'", sql or "")]
    out["qs_literals"] = len(lits)
    out["qs_literals_exist"] = sum(literal_exists(x, values, sorted_values) for x in lits) / len(lits) if lits else 1.0
    out["qs_literal_missing"] = int(any(not literal_exists(x, values, sorted_values) for x in lits))
    mismatches = 0
    for name, (qpat, spat) in INTENTS.items():
        qi = bool(re.search(qpat, text, re.I))
        si = bool(re.search(spat, sql or "", re.I | re.S))
        out[f"qs_q_{name}"] = int(qi)
        out[f"qs_missing_{name}"] = int(qi and not si)
        mismatches += int(qi and not si)
    out["qs_intent_mismatches"] = mismatches
    out["qs_q_list"] = int(bool(re.search(r"\blist\b|\bwhich \w+s\b|\bwhat are\b|\bname the\b", text, re.I)))
    return out


def execution_features(r, q):
    rows = r["rows"] or []
    cells = [v for row in rows for v in row]
    numeric = [v for v in cells if isinstance(v, (int, float)) and not isinstance(v, bool)]
    ok = r["status"] == "ok"
    first = rows[0][0] if rows and rows[0] else None
    pct_q = bool(re.search(r"\bpercent|\bpercentage\b", q["question"], re.I))
    return {
        "exe_error": int(r["status"] == "error"),
        "exe_timeout": int(r["status"] == "timeout"),
        "exe_empty": int(ok and r["n_rows"] == 0),
        "exe_rows_log": math.log1p(r["n_rows"]) if ok else 0.0,
        "exe_one_row": int(ok and r["n_rows"] == 1),
        "exe_cols": r["n_cols"],
        "exe_null_frac": (sum(v is None for v in cells) / len(cells)) if cells else 0.0,
        "exe_all_zero": int(bool(cells) and len(numeric) == len(cells) and all(v == 0 for v in numeric)),
        "exe_truncated": int(bool(r["truncated"])),
        "exe_seconds_log": math.log1p(r["seconds"] or 0.0),
        "exe_numeric_answer": int(isinstance(first, (int, float)) and not isinstance(first, bool)),
        "exe_pct_looks_fraction": int(pct_q and isinstance(first, (int, float)) and 0 < abs(first) < 1),
    }


def agreement_features(group):
    """group: all labeled candidates of one question."""
    keys = [r["result_key"] for r in group]
    ok_keys = [k for k in keys if k is not None]
    counts = Counter(ok_keys)
    top = max(counts.values()) if counts else 0
    out = []
    for r in group:
        k = r["result_key"]
        same = counts[k] - 1 if k is not None else 0
        others_ok = len(ok_keys) - (1 if k is not None else 0)
        out.append({
            "agr_same_answer": same,
            "agr_same_frac": same / others_ok if others_ok else 0.0,
            "agr_is_most_common": int(k is not None and counts[k] == top),
            "agr_distinct_answers": len(counts),
            "agr_ok_in_group": len(ok_keys),
        })
    return out


def build(labels_path, questions_path=ROOT / "data" / "questions" / "questions.jsonl"):
    qs = {json.loads(line)["qid"]: json.loads(line) for line in open(questions_path)}
    groups = defaultdict(list)
    for line in open(labels_path):
        r = json.loads(line)
        groups[r["qid"]].append(r)
    vals = {}
    records = []
    for qid, group in groups.items():
        q = qs[qid]
        if q["db"] not in vals:
            vals[q["db"]] = db_values(q["db"])
        values, sorted_values = vals[q["db"]]
        group.sort(key=lambda r: r["cand"])
        for r, agr in zip(group, agreement_features(group)):
            records.append({
                "qid": qid, "cand": r["cand"], "db": r["db"], "split": r["split"], "template": r["template"],
                "new_pattern": q["new_pattern"], "correct": int(r["correct"]),
                "correct_strict": int(r["correct_strict"]), "result_key": r["result_key"],
                **execution_features(r, q), **agr,
                **question_sql_features(q, r["sql"], values, sorted_values), **sql_features(r["sql"]),
            })
    return pd.DataFrame(records)


FEATURE_PREFIXES = ("exe_", "agr_", "qs_", "sql_")


def feature_columns(df):
    return [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]


if __name__ == "__main__":
    df = build(sys.argv[1])
    out = pathlib.Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} candidates x {len(feature_columns(df))} features -> {out}")
