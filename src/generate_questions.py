"""Fill the question patterns with real values, compute the gold answers and split the questions.

Usage: python src/generate_questions.py data/questions/questions.jsonl [per_template] [seed]

Splits: train, train_reserve (extra training questions, not used), test_in_domain
(new_pattern marks patterns held out from training), test_out_of_domain (movies),
test_unused (cut to get round test sizes) and dropped (ambiguous questions).
"""
import json
import pathlib
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import templates_flights  # noqa: E402
import templates_movies  # noqa: E402
import templates_nba  # noqa: E402
from common import connect_ro, run_sql  # noqa: E402

TRAIN_MODULES = [templates_flights, templates_nba]   # training + in-domain test
OUT_OF_DOMAIN_MODULES = [templates_movies]           # out-of-domain test only
HOLDOUT_SHARE = 0.3
TRAIN_PER_DB = 200   # training questions kept per database; the rest become "train_reserve"

# Ambiguous questions found by check_gold.py: one wording counts the director when they
# act in their own films, the other wording doesn't.
DROPPED = {
    "q1289": ("mv_director_favorite_actor", "Robert Redford", "director acts in own films: ambiguous"),
    "q1305": ("mv_director_favorite_actor", "Rob Reiner", "director acts in own films: ambiguous"),
}

# Test set sizes. In-domain is 200 from seen patterns + 250 from new patterns.
TEST_SIZES = {"in_domain_seen": 200, "in_domain_new": 250, "out_of_domain": 350}
TEST_POOLS = {
    "in_domain_seen": lambda x: x["split"] == "test_in_domain" and not x["new_pattern"],
    "in_domain_new": lambda x: x["split"] == "test_in_domain" and x["new_pattern"],
    "out_of_domain": lambda x: x["split"] == "test_out_of_domain",
}


def sql_safe(params):
    return {k: v.replace("'", "''") if isinstance(v, str) else v for k, v in params.items()}


def distinct(values):
    vals = [round(v, 9) if isinstance(v, float) else v for v in values]
    return len(set(vals)) == len(vals)


def all_zero(rows):
    cells = [v for r in rows for v in r]
    return all(isinstance(v, (int, float)) and v == 0 for v in cells)


def make_instances(t, pools, n, rng):
    made, seen_sql, rejects = [], set(), Counter()
    for _ in range(n * 30):
        if len(made) >= n:
            break
        params = t.sample(pools, rng)
        if params is None:
            rejects["no_params"] += 1
            continue
        sql = t.sql.format(**sql_safe(params))
        if sql in seen_sql:
            rejects["duplicate"] += 1
            continue
        seen_sql.add(sql)
        res = run_sql(t.db, sql, timeout=20)
        if res["status"] != "ok":
            rejects["sql_" + res["status"]] += 1
            print(f"  !! {t.id}: {res['error']}")
            continue
        if not (t.min_rows <= res["n_rows"] <= t.max_rows):
            rejects["row_count"] += 1
            continue
        if any(v is None for r in res["rows"] for v in r):
            rejects["null"] += 1
            continue
        if t.nonzero and all_zero(res["rows"]):
            rejects["zero"] += 1
            continue
        if t.tie_sql:
            tie = run_sql(t.db, t.tie_sql.format(**sql_safe(params)), timeout=20)
            if tie["status"] != "ok" or not distinct([r[0] for r in tie["rows"]]):
                rejects["tie"] += 1
                continue
        made.append({
            "db": t.db, "template": t.id,
            "question": rng.choice(t.phrasings).format(**params),
            "gold_sql": sql, "gold_columns": res["columns"], "gold_rows": res["rows"],
            "precision": t.precision, "ordered": t.ordered, "col_order": t.col_order,
            "tags": list(t.tags), "params": {k: v for k, v in params.items()},
            "gold_seconds": res["seconds"],
        })
    return made, rejects


def cap_training(rows, db, keep, seed):
    """Keep `keep` training questions of one database, spread over its patterns.
    The rest become train_reserve.
    """
    rng = random.Random(f"{seed}-cap-{db}")
    groups = defaultdict(list)
    for x in rows:
        if x["db"] == db and x["split"] == "train":
            groups[x["template"]].append(x)
    sizes = {t: len(g) for t, g in groups.items()}
    if sum(sizes.values()) <= keep:
        return
    cap = max(c for c in range(max(sizes.values()) + 1) if sum(min(n, c) for n in sizes.values()) <= keep)
    quota = {t: min(n, cap) for t, n in sizes.items()}
    extra = sorted(t for t, n in sizes.items() if n > cap)
    for t in rng.sample(extra, keep - sum(quota.values())):
        quota[t] += 1
    for t in sorted(groups):
        kept = {id(x) for x in rng.sample(groups[t], quota[t])}
        for x in groups[t]:
            if id(x) not in kept:
                x["split"] = "train_reserve"


def trim_test(rows, pool, keep, seed):
    """Keep `keep` questions of one test pool, spread over its patterns.
    The rest become test_unused.
    """
    rng = random.Random(f"{seed}-trim-{pool}")
    groups = defaultdict(list)
    for x in rows:
        if TEST_POOLS[pool](x):
            groups[x["template"]].append(x)
    sizes = {t: len(g) for t, g in groups.items()}
    assert sum(sizes.values()) >= keep, f"{pool}: only {sum(sizes.values())} questions"
    cap = max(c for c in range(max(sizes.values()) + 1) if sum(min(n, c) for n in sizes.values()) <= keep)
    quota = {t: min(n, cap) for t, n in sizes.items()}
    extra = sorted(t for t, n in sizes.items() if n > cap)
    for t in rng.sample(extra, keep - sum(quota.values())):
        quota[t] += 1
    for t in sorted(groups):
        kept = {id(x) for x in rng.sample(groups[t], quota[t])}
        for x in groups[t]:
            if id(x) not in kept:
                x["split"], x["unused_reason"] = "test_unused", f"trimmed {pool} to {keep} questions"


def main(out_path, per_template=20, seed=5937):
    rng = random.Random(seed)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, report = [], []
    for mod in TRAIN_MODULES + OUT_OF_DOMAIN_MODULES:
        out_of_domain = mod in OUT_OF_DOMAIN_MODULES
        con = connect_ro(mod.DB)
        pools = mod.pools(con)
        con.close()
        ids = sorted(t.id for t in mod.TEMPLATES)
        held = set() if out_of_domain else set(
            random.Random(f"{seed}-{mod.DB}").sample(ids, round(len(ids) * HOLDOUT_SHARE)))
        for t in mod.TEMPLATES:
            inst, rejects = make_instances(t, pools, per_template, rng)
            if out_of_domain:
                for x in inst:
                    x["split"], x["new_pattern"] = "test_out_of_domain", True
            elif t.id in held:
                for x in inst:
                    x["split"], x["new_pattern"] = "test_in_domain", True
            else:
                rng.shuffle(inst)
                cut = round(len(inst) * 0.7)
                for i, x in enumerate(inst):
                    x["split"], x["new_pattern"] = ("train" if i < cut else "test_in_domain"), False
            rows.extend(inst)
            label = "OUT-OF-DOMAIN" if out_of_domain else ("HELD-OUT" if t.id in held else "")
            report.append((t.db, t.id, label, len(inst), dict(rejects)))
    for mod in TRAIN_MODULES:
        cap_training(rows, mod.DB, TRAIN_PER_DB, seed)
    for i, x in enumerate(rows):
        x["qid"] = f"q{i:04d}"
    for qid, (template, name, reason) in DROPPED.items():
        x = rows[int(qid[1:])]
        assert x["template"] == template and name in x["question"], f"{qid} is not the expected question"
        x["split"], x["dropped_reason"] = "dropped", reason
    for pool, keep in TEST_SIZES.items():
        trim_test(rows, pool, keep, seed)
    with out.open("w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")

    for db, tid, held, n, rej in report:
        flag = "  <-- check" if n < per_template // 2 else ""
        print(f"{db:8s} {tid:34s} {held:13s} {n:3d} made  rejects={rej}{flag}")
    by = defaultdict(Counter)
    for x in rows:
        by[x["db"]][x["split"]] += 1
    print("\nTotal questions:", len(rows))
    for db, c in by.items():
        print(f"  {db:8s} {dict(c)}")
    in_dom = [x for x in rows if x["split"] == "test_in_domain"]
    print(f"  in-domain test: {len(in_dom)} questions, {sum(x['new_pattern'] for x in in_dom)} of them from held-out patterns")


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
