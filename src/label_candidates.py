"""Run every candidate query and mark it right or wrong.

Usage: python src/label_candidates.py results/candidates/qwen2.5-coder-3b.jsonl results/labels/qwen2.5-coder-3b.jsonl

correct uses common.results_match (a name split over two columns also counts) and
correct_strict leaves that step out. Queries run read-only with a 5 second limit.
"""
import hashlib
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT, _norm, results_match, run_sql  # noqa: E402

TIMEOUT = 5.0
MAX_ROWS = 5000
KEEP_ROWS = 50


def result_key(rows, precision, ordered):
    """Hash of the normalized result, so equal answers get the same key."""
    norm = [tuple(_norm(v, precision) for v in r) for r in rows]
    if not ordered:
        norm = sorted(norm, key=repr)
    return hashlib.sha1(repr(norm).encode()).hexdigest()[:16]


def label_question(args):
    q, cand = args
    out = []
    for i, c in enumerate(cand["candidates"]):
        res = run_sql(q["db"], c["sql"], timeout=TIMEOUT, max_rows=MAX_ROWS) if c["sql"] else {
            "status": "error", "error": "no SQL found in the answer", "columns": [], "rows": [],
            "n_rows": 0, "truncated": False, "seconds": 0.0}
        ok = res["status"] == "ok"
        correct = ok and results_match(q["gold_rows"], res["rows"], q["precision"], q["ordered"])
        strict = ok and results_match(q["gold_rows"], res["rows"], q["precision"], q["ordered"], join_names=False)
        out.append({
            "qid": q["qid"], "cand": i, "db": q["db"], "split": q["split"], "template": q["template"],
            "sql": c["sql"], "status": res["status"], "error": res["error"],
            "n_rows": res["n_rows"], "n_cols": len(res["columns"]), "columns": res["columns"],
            "truncated": res["truncated"], "seconds": res["seconds"],
            "rows": res["rows"][:KEEP_ROWS],
            "result_key": result_key(res["rows"], q["precision"], q["ordered"]) if ok else None,
            "correct": bool(correct), "correct_strict": bool(strict),
        })
    return out


def main(cand_path, out_path, questions_path=ROOT / "data" / "questions" / "questions.jsonl", workers=8):
    qs = {json.loads(line)["qid"]: json.loads(line) for line in open(questions_path)}
    cands = [json.loads(line) for line in open(cand_path)]
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with ProcessPoolExecutor(workers) as pool, out.open("w") as f:
        for rows in pool.map(label_question, [(qs[c["qid"]], c) for c in cands], chunksize=4):
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
            done += 1
            if done % 200 == 0:
                print(f"labeled {done}/{len(cands)} questions", flush=True)
    print(f"done: {done} questions")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
