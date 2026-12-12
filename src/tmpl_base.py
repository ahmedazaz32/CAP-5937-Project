"""Template class for the question patterns: wordings with blanks, gold SQL and a
function that picks values for the blanks.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


@dataclass
class Template:
    id: str
    db: str
    phrasings: list            # question wordings with {blanks}
    sql: str                   # gold SQL with the same {blanks}
    sample: Callable           # (pools, rng) -> dict of blank values, or None
    precision: int = 2         # decimals used when comparing numbers
    ordered: bool = False      # row order matters (ranked lists)
    col_order: bool = False    # column order matters (several numeric columns)
    tie_sql: Optional[str] = None  # ranked metric values; all must differ (no ties at the cut)
    nonzero: bool = False      # reject instances whose answer is 0
    min_rows: int = 1
    max_rows: int = 12
    tags: tuple = field(default_factory=tuple)


def pick(rng, items):
    return items[rng.randrange(len(items))] if items else None
