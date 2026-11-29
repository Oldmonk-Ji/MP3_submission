"""Schema-only validity guard for constrained T5 decoding.

A query may only finish when it compiles against an EMPTY database built from the
tool-provided schema: while the partial query does not parse and compile, the EOS
token is masked and decoding continues (bounded number of rejections). No
benchmark data is read; the guard is DDL-only and purely local.
"""
import sqlite3
import threading

import sqlglot
from sqlglot import exp

_CACHE = {}
_LOCK = threading.Lock()


def _ddl(schema):
    statements = []
    for table in schema or []:
        columns = []
        for column in table.get("columns", []):
            kind = str(column.get("type") or "text")
            columns.append(f'"{column["name"]}" {kind}')
        statements.append(f'CREATE TABLE "{table["name"]}" (' + ", ".join(columns) + ");")
    return statements


def connection(db_id, schema):
    """Return a cached empty in-memory database for one schema."""
    key = (db_id, id(schema))
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        con = sqlite3.connect(":memory:")
        for statement in _ddl(schema):
            try:
                con.execute(statement)
            except sqlite3.Error:
                pass
        con.commit()
        _CACHE[key] = con
        return con


def strip_db_prefix(text, db_id="database"):
    text = (text or "").strip()
    if "|" in text:
        prefix, _, rest = text.partition("|")
        if prefix.strip().lower() in (db_id.lower(), "database"):
            return rest.strip()
    return text


def valid(sql, con, max_bytes=16000):
    """True when the statement parses and compiles against the empty schema."""
    if not sql or not sql.strip() or len(sql.encode()) > max_bytes:
        return False
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:  # noqa: BLE001
        return False
    if tree is None or not isinstance(tree, (exp.Select, exp.SetOperation)):
        return False
    if any(isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Create,
                             exp.Drop, exp.Command, exp.Into)) for node in tree.walk()):
        return False
    try:
        con.execute("EXPLAIN " + sql)
    except sqlite3.Error:
        return False
    return True


try:
    import torch
    from transformers import LogitsProcessor
except Exception:  # noqa: BLE001
    LogitsProcessor = object  # type: ignore


class EOSGuard(LogitsProcessor):
    """Reject EOS while the partial query cannot compile against the schema."""

    def __init__(self, tokenizer, con, db_id="database", max_rejections=24,
                 top_consider=6):
        self.tokenizer = tokenizer
        self.con = con
        self.db_id = db_id
        self.max_rejections = max_rejections
        self.top_consider = top_consider
        self.rejections = 0
        self.validations = 0
        self.cache = {}

    def __call__(self, input_ids, scores):
        try:
            import torch
        except Exception:  # noqa: BLE001
            return scores
        eos = self.tokenizer.eos_token_id
        if eos is None:
            return scores
        width = min(self.top_consider, scores.shape[-1])
        top = torch.topk(scores, k=width, dim=-1).indices
        masks = []
        changed = False
        for index in range(input_ids.shape[0]):
            if eos not in top[index].tolist():
                masks.append(False)
                continue
            key = tuple(input_ids[index].tolist())
            verdict = self.cache.get(key)
            if verdict is None:
                text = self.tokenizer.decode(input_ids[index], skip_special_tokens=True)
                sql = strip_db_prefix(text, self.db_id)
                if not sql or sql.strip().lower() in ("", "database"):
                    verdict = False
                else:
                    verdict = valid(sql, self.con)
                self.cache[key] = verdict
                self.validations += 1
            if not verdict:
                masks.append(True)
                changed = True
            else:
                masks.append(False)
        if not changed:
            return scores
        if self.rejections >= self.max_rejections:
            return scores
        out = scores.clone()
        for index, mask in enumerate(masks):
            if mask:
                out[index, eos] = float("-inf")
                self.rejections += 1
                if self.rejections >= self.max_rejections:
                    break
        return out
