"""The prompt the model gets for each question.

Run python src/prompts.py once to save the schema files in data/prompts/.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DB_TITLES, ROOT, schema_text  # noqa: E402

SCHEMA_DIR = ROOT / "data" / "prompts"
PROMPT_DBS = ["flights", "nba", "movies"]

SYSTEM = "You are an expert data analyst who writes SQLite queries."

USER = """Database: {title}

{schema}

Write one SQLite query that answers the question below.
- Use only the tables and columns shown above.
- Put the query in a ```sql code block and write nothing else.

Question: {question}"""

_cache = {}


def schema_for(db):
    if db not in _cache:
        _cache[db] = (SCHEMA_DIR / f"schema_{db}.txt").read_text()
    return _cache[db]


def build_messages(q):
    """Chat messages for one question."""
    user = USER.format(title=DB_TITLES[q["db"]], schema=schema_for(q["db"]), question=q["question"])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def save_schemas():
    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    for db in PROMPT_DBS:
        text = schema_text(db)
        (SCHEMA_DIR / f"schema_{db}.txt").write_text(text)
        print(f"{db}: {len(text):,} characters")


if __name__ == "__main__":
    save_schemas()
