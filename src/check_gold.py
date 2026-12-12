"""Compare the gold answers with a second query written separately for each pattern.

Usage: python src/check_gold.py data/questions/second_queries
"""
import json
import pathlib
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT, results_match, run_sql  # noqa: E402


def sql_safe(params):
    return {k: v.replace("'", "''") if isinstance(v, str) else v for k, v in params.items()}


def main(folder, questions_path=ROOT / "data" / "questions" / "questions.jsonl"):
    agent = {}
    for f in sorted(pathlib.Path(folder).glob("agent_sql_*.json")):
        agent.update(json.load(open(f)))
    qs = [json.loads(line) for line in open(questions_path)]
    stats = defaultdict(lambda: {"agree": 0, "disagree": 0, "examples": []})
    for q in qs:
        if q["split"] == "dropped":  # removed as ambiguous after an earlier run of this check
            continue
        entry = agent.get(q["template"])
        if entry is None:
            stats[q["template"]]["missing"] = True
            continue
        try:
            sql = entry["sql"].format(**sql_safe(q["params"]))
            res = run_sql(q["db"], sql, timeout=30)
        except Exception as exc:  # a blank name the template doesn't know, etc.
            res = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "rows": []}
        same = res["status"] == "ok" and results_match(q["gold_rows"], res["rows"], q["precision"], q["ordered"])
        s = stats[q["template"]]
        s["agree" if same else "disagree"] += 1
        if not same and len(s["examples"]) < 3:
            s["examples"].append({"qid": q["qid"], "question": q["question"], "gold": q["gold_rows"][:5],
                                  "agent": res["rows"][:5] if res["status"] == "ok" else res["error"]})
    full = sum(1 for s in stats.values() if not s["disagree"] and not s.get("missing"))
    print(f"{len(stats)} patterns: {full} agree on every question\n")
    for t, s in sorted(stats.items(), key=lambda kv: -kv[1]["disagree"]):
        if s.get("missing"):
            print(f"MISSING  {t}")
        elif s["disagree"]:
            print(f"DIFFER   {t}: {s['disagree']} of {s['agree'] + s['disagree']} questions")
            print(f"         agent note: {agent[t].get('note', '')}")
            for e in s["examples"]:
                print(f"         {e['qid']} {e['question']}\n           gold={e['gold']}  agent={e['agent']}")
    return stats


if __name__ == "__main__":
    main(sys.argv[1])
