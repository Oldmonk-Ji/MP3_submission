"""Schema and SQL helpers for the repair agent (own implementation)."""
import difflib
import re

import sqlglot
from sqlglot import exp


def parse(sql):
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        return tree
    except Exception:  # noqa: BLE001
        return None


def render(tree):
    try:
        return tree.sql(dialect="sqlite")
    except Exception:  # noqa: BLE001
        return None


def canon(sql):
    tree = parse(sql)
    if tree is None:
        return " ".join(sql.split()).rstrip(";").lower()
    return render(tree).lower()


class Schema:
    """Index over the tool-provided schema."""

    def __init__(self, schema):
        self.tables = {}
        for table in schema or []:
            self.tables[table["name"].lower()] = {
                "name": table["name"],
                "columns": [column["name"] for column in table.get("columns", [])],
                "fks": table.get("foreign_keys", []) or [],
            }
        self.by_column = {}
        for tname, meta in self.tables.items():
            for column in meta["columns"]:
                self.by_column.setdefault(column.lower(), []).append((tname, column))

    def has_table(self, name):
        return name.lower() in self.tables

    def display(self, name):
        meta = self.tables.get(name.lower())
        return meta["name"] if meta else name

    def columns(self, name):
        meta = self.tables.get(name.lower())
        return meta["columns"] if meta else []

    def owners(self, column):
        return self.by_column.get(column.lower(), [])

    def fk_edges(self):
        edges = {}
        for tname, meta in self.tables.items():
            for fk in meta["fks"]:
                other = str(fk.get("table", "")).lower()
                if other in self.tables:
                    edges.setdefault(tname, set()).add(other)
                    edges.setdefault(other, set()).add(tname)
        return edges

    def fk_path(self, start, goal, max_hops=3):
        """Shortest declared FK path, or None when absent/ambiguous."""
        start, goal = start.lower(), goal.lower()
        if start == goal:
            return [start]
        edges = self.fk_edges()
        frontier = [[start]]
        seen = {start}
        while frontier and len(frontier[0]) <= max_hops:
            path = frontier.pop(0)
            for nxt in sorted(edges.get(path[-1], ())):
                if nxt in seen:
                    continue
                if nxt == goal:
                    return path + [nxt]
                seen.add(nxt)
                frontier.append(path + [nxt])
        return None

    def fk_join(self, left, right):
        """(left_col, right_col) for a declared FK between the two tables."""
        for src, dst in ((left, right), (right, left)):
            meta = self.tables.get(src.lower())
            if not meta:
                continue
            for fk in meta["fks"]:
                if str(fk.get("table", "")).lower() == dst.lower():
                    return src, str(fk["from"]), dst, str(fk["to"])
        return None


def tables_of(tree):
    return [table.name for table in tree.find_all(exp.Table) if table.name]


def aliases(tree):
    """alias -> real table name."""
    out = {}
    for table in tree.find_all(exp.Table):
        if table.name:
            out[(table.alias_or_name or table.name).lower()] = table.name.lower()
    return out


def select_items(tree):
    if isinstance(tree, exp.Select):
        return list(tree.expressions)
    return []


def has_aggregate(tree):
    return any(True for _ in tree.find_all(exp.AggFunc))


def close_name(word, candidates, cutoff=0.78):
    matches = difflib.get_close_matches(word, candidates, n=1, cutoff=cutoff)
    return matches[0] if matches else None


def question_lower(question):
    return " " + re.sub(r"\s+", " ", question.lower()) + " "


def mentions(question, *patterns):
    return any(re.search(pattern, question) for pattern in patterns)


def add_join(tree, left_alias, right_alias, left_col, right_col):
    clone = tree.copy()
    join = exp.Join(this=exp.to_table(right_alias), on=exp.EQ(
        this=exp.column(left_col, table=left_alias),
        expression=exp.column(right_col, table=right_alias)))
    joins = list(clone.args.get("joins") or [])
    clone.set("joins", joins + [join])
    return clone


def wrap_count_star(tree):
    """Turn a grouped key query into a grouped count of child rows."""
    clone = tree.copy()
    if not isinstance(clone, exp.Select):
        return None
    groups = clone.args.get("group")
    if not groups:
        return None
    clone.set("expressions", [exp.Count(this=exp.Star())])
    return clone
