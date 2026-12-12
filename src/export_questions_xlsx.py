"""Save a spreadsheet copy of questions.jsonl, just for reading the questions.

Usage: python src/export_questions_xlsx.py data/questions/questions.jsonl data/questions/questions.xlsx
"""
import json
import re
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="DCE6F1")
THIN = Side(style="thin", color="A6A6A6")

# (header, width, wrap text)
COLUMNS = [
    ("ID", 8, False),
    ("Set", 19, False),
    ("Database", 10, False),
    ("New pattern?", 13, False),
    ("Pattern", 30, False),
    ("Question", 70, True),
    ("Correct answer", 40, True),
    ("Answer rows", 12, False),
    ("Correct SQL", 90, False),
    ("Decimals compared", 18, False),
    ("Order matters?", 15, False),
]

SETS = ["train", "train_reserve", "test_in_domain", "test_out_of_domain", "test_unused", "dropped"]
DATABASES = ["flights", "nba", "movies"]


def show_answer(rows):
    """One value as is, several rows joined with '; '."""
    cells = [" | ".join(str(v) for v in r) for r in rows]
    return cells[0] if len(cells) == 1 else "; ".join(cells)


def cell_value(rows):
    """Keep a single number as a number so it sorts properly."""
    if len(rows) == 1 and len(rows[0]) == 1 and isinstance(rows[0][0], (int, float)):
        return rows[0][0]
    return show_answer(rows)


def style_header(ws, row, ncols):
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = Font(name=FONT, bold=True)
        cell.fill = HEADER_FILL
        cell.border = Border(bottom=THIN)
        cell.alignment = Alignment(vertical="center", wrap_text=True)


def questions_sheet(ws, rows):
    ws.title = "Questions"
    ws.append([h for h, _, _ in COLUMNS])
    style_header(ws, 1, len(COLUMNS))
    for x in rows:
        ws.append([
            x["qid"], x["split"], x["db"], "Yes" if x["new_pattern"] else "No", x["template"],
            x["question"], cell_value(x["gold_rows"]), len(x["gold_rows"]),
            re.sub(r"\s+", " ", x["gold_sql"]).strip(), x["precision"], "Yes" if x["ordered"] else "No",
        ])
    for i, (_, width, wrap) in enumerate(COLUMNS, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width
        for (cell,) in ws.iter_rows(min_row=2, min_col=i, max_col=i):
            cell.font = Font(name=FONT)
            cell.alignment = Alignment(vertical="top", wrap_text=wrap, horizontal="left")
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    return len(rows) + 1  # last data row


def summary_sheet(ws, last):
    ws.title = "Summary"
    ws["A1"] = "Number of questions in each set (counted from the Questions sheet)"
    ws["A1"].font = Font(name=FONT, bold=True, size=12)
    ws.append([])
    ws.append(["Database"] + SETS + ["Total"])
    style_header(ws, 3, len(SETS) + 2)
    sets = f"Questions!$B$2:$B${last}"
    dbs = f"Questions!$C$2:$C${last}"
    for r, db in enumerate(DATABASES, start=4):
        ws.cell(row=r, column=1, value=db)
        for c, s in enumerate(SETS, start=2):
            ws.cell(row=r, column=c, value=f'=COUNTIFS({dbs},$A{r},{sets},{get_column_letter(c)}$3)')
        ws.cell(row=r, column=len(SETS) + 2, value=f"=SUM(B{r}:{get_column_letter(len(SETS) + 1)}{r})")
    total = 4 + len(DATABASES)
    ws.cell(row=total, column=1, value="Total")
    for c in range(2, len(SETS) + 3):
        col = get_column_letter(c)
        ws.cell(row=total, column=c, value=f"=SUM({col}4:{col}{total - 1})")
    note = total + 2
    ws.cell(row=note, column=1, value="In-domain test questions from patterns never used in training")
    ws.cell(row=note, column=len(SETS) + 2, value=f'=COUNTIFS({sets},"test_in_domain",Questions!$D$2:$D${last},"Yes")')
    for row in ws.iter_rows(min_row=4, max_row=note):
        for cell in row:
            cell.font = Font(name=FONT, bold=cell.row == total)
            if cell.column > 1:
                cell.number_format = "#,##0"
    for c in range(2, len(SETS) + 3):
        ws.cell(row=total, column=c).border = Border(top=THIN)
    ws.column_dimensions["A"].width = 14
    for c in range(2, len(SETS) + 3):
        ws.column_dimensions[get_column_letter(c)].width = 20


ABOUT = [
    ("ID", "The question's ID (qid) in questions.jsonl."),
    ("Set", "train = used for training (200 per database). train_reserve = extra training questions, not used unless more training data is needed. dropped = ambiguous questions removed after the second-query check. test_in_domain = new flights or NBA questions, never used in "
            "training. test_out_of_domain = questions on the movies database, which nothing is trained on. "
            "test_unused = test questions left out at random (fixed seed, before any test result) to give the test "
            "sets round sizes: 450 in-domain (200 seen-pattern + 250 new-pattern) and 350 out-of-domain."),
    ("Database", "Which database the question is about: flights, nba or movies."),
    ("New pattern?", "Yes = the question comes from a pattern that has no questions in the training set."),
    ("Pattern", "The question pattern (template) the question was made from."),
    ("Question", "The English question the AI model is given."),
    ("Correct answer", "The result of the correct SQL. Several rows are joined with '; ' in the order the SQL returns them."),
    ("Answer rows", "How many rows the correct answer has."),
    ("Correct SQL", "The SQL that produces the correct answer (line breaks removed for display)."),
    ("Decimals compared", "Numbers are rounded to this many decimals before an answer is compared with the correct one."),
    ("Order matters?", "Yes = the rows must come back in the same order (for example 'top 3 ... in order')."),
]


def about_sheet(ws):
    ws.title = "About"
    ws["A1"] = "Readable copy of data/questions/questions.jsonl"
    ws["A1"].font = Font(name=FONT, bold=True, size=12)
    ws["A2"] = ("The .jsonl file is the master copy the code reads. This spreadsheet is made from it by "
                "src/export_questions_xlsx.py and is only for looking through the questions.")
    ws["A2"].font = Font(name=FONT)
    ws.append([])
    ws.append(["Column", "Meaning"])
    style_header(ws, 4, 2)
    for name, text in ABOUT:
        ws.append([name, text])
    for row in ws.iter_rows(min_row=5):
        for cell in row:
            cell.font = Font(name=FONT, bold=cell.column == 1)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 100


def main(src, dst):
    rows = [json.loads(line) for line in open(src)]
    wb = Workbook()
    last = questions_sheet(wb.active, rows)
    summary_sheet(wb.create_sheet(), last)
    about_sheet(wb.create_sheet())
    wb.calculation.fullCalcOnLoad = True  # Excel computes the Summary counts when the file opens
    wb.save(dst)
    print(f"Wrote {len(rows)} questions to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
