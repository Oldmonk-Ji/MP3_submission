"""Repairs driven by the executor's own error messages.

These are the most reliable edits available: the engine states exactly which
identifier is unknown, ambiguous or misused, and the tool-provided schema says
where that identifier really lives.
"""
import re

import sqlglot
from sqlglot import exp

from sqlkit import Schema, aliases, close_name, parse, render, tables_of


def _variants(sql, candidates):
    out = []
    for new_sql in candidates:
        if new_sql and new_sql != sql:
            out.append(new_sql)
    return list(dict.fromkeys(out))


def _replace_column(tree, target_columns, table_alias, column_name):
    clone = tree.copy()
    nodes = list(clone.find_all(exp.Column))
    for index, node in enumerate(nodes):
        if index >= len(target_columns):
            break
    return clone


def repair_error(sql, error, schema):
    """Return (sql, family) candidates repairing the reported error."""
    if not error:
        return []
    message = str(error.get("message") or "")
    tree = parse(sql)
    if tree is None:
        return []
    ctx = Schema(schema)
    bound = aliases(tree)
    out = []

    match = re.search(r"no such column: ([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?)", message)
    if match:
        reference = match.group(1)
        if "." in reference:
            table_alias, column = reference.split(".", 1)
            owners = [(t, c) for t, c in ctx.owners(column) if t in bound]
            if owners:
                target_table = owners[0][0]
                source_columns = list(tree.find_all(exp.Column))
                for candidate_table in {t for t, _c in owners}:
                    clone = tree.copy()
                    alias_target = None
                    for alias, real in aliases(clone).items():
                        if real == candidate_table:
                            alias_target = alias
                            break
                    if alias_target is None:
                        continue
                    for node in list(clone.find_all(exp.Column)):
                        if node.name.lower() != column.lower():
                            continue
                        node.set("table", exp.to_identifier(alias_target))
                    out.append(render(clone))
            else:
                pool = []
                for table in bound.values():
                    pool.extend(ctx.columns(table))
                fixed = close_name(column, [name.lower() for name in pool])
                if fixed:
                    clone = tree.copy()
                    for node in list(clone.find_all(exp.Column)):
                        if node.name.lower() == column.lower():
                            node.set("this", exp.to_identifier(fixed))
                    out.append(render(clone))
        else:
            owners = [(t, c) for t, c in ctx.owners(reference) if t in bound]
            if len(owners) >= 1:
                for candidate_table in sorted({t for t, _c in owners}):
                    alias_target = next((a for a, real in bound.items()
                                         if real == candidate_table), None)
                    if alias_target is None:
                        continue
                    clone = tree.copy()
                    for node in list(clone.find_all(exp.Column)):
                        if node.name.lower() == reference.lower() and not node.table:
                            node.set("this", exp.to_identifier(owners[0][1]))
                            node.set("table", exp.to_identifier(alias_target))
                    out.append(render(clone))
            else:
                pool = []
                for table in bound.values():
                    pool.extend(ctx.columns(table))
                fixed = close_name(reference, [name.lower() for name in pool])
                if fixed:
                    targets = [(t, c) for t, c in ctx.owners(fixed) if t in bound]
                    if len(targets) == 1:
                        alias_target = next((a for a, real in bound.items()
                                             if real == targets[0][0]), None)
                        clone = tree.copy()
                        for node in list(clone.find_all(exp.Column)):
                            if node.name.lower() == reference.lower():
                                node.set("this", exp.to_identifier(targets[0][1]))
                                if alias_target:
                                    node.set("table", exp.to_identifier(alias_target))
                        out.append(render(clone))

    match = re.search(r"ambiguous column name: ([A-Za-z_][\w]*)", message)
    if match:
        column = match.group(1)
        owners = [(t, c) for t, c in ctx.owners(column) if t in bound]
        for candidate_table, real_name in owners:
            alias_target = next((a for a, real in bound.items() if real == candidate_table), None)
            if alias_target is None:
                continue
            clone = tree.copy()
            for node in list(clone.find_all(exp.Column)):
                if node.name.lower() == column.lower() and not node.table:
                    node.set("this", exp.to_identifier(real_name))
                    node.set("table", exp.to_identifier(alias_target))
            out.append(render(clone))

    match = re.search(r"no such table: ([A-Za-z_][\w]*)", message)
    if match:
        table = match.group(1)
        fixed = close_name(table, list(ctx.tables.keys()))
        if fixed:
            clone = tree.copy()
            for node in list(clone.find_all(exp.Table)):
                if node.name.lower() == table.lower():
                    node.set("this", exp.to_identifier(ctx.tables[fixed]["name"]))
            out.append(render(clone))

    if "misuse of aggregate" in message or "not in GROUP BY" in message:
        clone = tree.copy()
        if isinstance(clone, exp.Select):
            items = list(clone.expressions)
            plain = [item for item in items
                     if not isinstance(item, exp.AggFunc)
                     and not (isinstance(item, exp.Alias) and isinstance(item.this, exp.AggFunc))]
            if plain:
                clone.set("group", exp.Group(expressions=[item.copy() for item in plain]))
                out.append(render(clone))

    return [(sql, "error_repair") for sql in _variants(sql, out)]
