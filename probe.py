"""One-call value probe (v3).

Single SELECT whose projection has one scalar subquery per text column; each
subquery returns the comma-separated (unit-separator joined) distinct stored
values that appear as a whole word / >=4-char prefix / multi-word match of the
question. Values are attached to the schema in the T5 prompt.

No benchmark data files are read directly: the query runs through the official
read-only execute tool.
"""
import re

STOP = set("what which who whom whose when where why how many much the a an of in on for to "
           "is are was were be been being do does did list show give find return tell me all "
           "each every per and or not no that this these those with by from as at it its their "
           "there have has had can could should would please".split())

MAX_COLUMNS = 80
MIN_VALUE_LENGTH = 2
MAX_VALUES_PER_COLUMN = 2
SEPARATOR = "char(31)"


def tokens(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    return [part.lower() for part in re.split(r"[^A-Za-z0-9]+", text) if part]


def content_tokens(text):
    return [part for part in tokens(text) if part and part not in STOP]


def is_text_type(kind):
    text = str(kind or "").lower()
    return any(marker in text for marker in ("char", "text", "clob", "string")) or text == ""


def text_columns(schema, limit=MAX_COLUMNS):
    columns = []
    for table in schema or []:
        for column in table.get("columns", []):
            if is_text_type(column.get("type")):
                columns.append((table["name"], str(column["name"])))
                if len(columns) >= limit:
                    return columns
    return columns


def build_probe(schema, question, max_columns=MAX_COLUMNS):
    """Return {"sql": str, "columns": [(table, column), ...]} or None."""
    question_text = str(question or "").lower().replace("'", "''")
    if not content_tokens(question):
        return None
    columns = text_columns(schema, max_columns)
    if not columns:
        return None
    projections = []
    for table_name, column_name in columns:
        subquery = (
            f'(SELECT group_concat(v, {SEPARATOR}) FROM ('
            f'SELECT DISTINCT "{column_name}" AS v FROM "{table_name}" '
            f'WHERE "{column_name}" IS NOT NULL '
            f'AND LENGTH("{column_name}") >= {MIN_VALUE_LENGTH} '
            f'AND INSTR(\'{question_text}\', LOWER("{column_name}")) > 0 '
            f'LIMIT 8))')
        projections.append(subquery)
    sql = "SELECT " + ", ".join(projections)
    if len(sql.encode()) > 15500:
        return None
    return {"sql": sql, "columns": columns}


def _value_matches(value, question_tokens):
    value = str(value).strip().lower()
    if not value:
        return False
    if value in question_tokens:
        return True
    if " " in value:
        parts = [part for part in re.split(r"[^a-z0-9]+", value) if part]
        if parts and all(part in question_tokens for part in parts):
            return True
    if len(value) >= 4 and any(token.startswith(value) for token in question_tokens):
        return True
    return False


def parse_feedback(feedback, question, columns):
    """Map (table_lower, column_lower) -> sorted values (max 2)."""
    values = {}
    if not feedback or not feedback.get("ok"):
        return values
    rows = feedback.get("rows") or []
    if not rows:
        return values
    row = rows[0]
    question_tokens = set(tokens(question))
    for index, cell in enumerate(row):
        if index >= len(columns) or not cell:
            continue
        table_name, column_name = columns[index]
        kept = []
        for part in str(cell).split("\x1f"):
            if not part or not _value_matches(part, question_tokens):
                continue
            text = part.strip()
            if text and text not in kept:
                kept.append(text)
        if kept:
            kept.sort(reverse=True)
            values[(table_name.lower(), column_name.lower())] = kept[:MAX_VALUES_PER_COLUMN]
    return values
