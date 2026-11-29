"""Generic, question-cued SQL repair rules.

Every rule is a local, semantic-preserving-where-possible edit driven by the
question text, the public example header/row count and the tool-provided
schema. No dataset-specific vocabulary, no task identifiers.
"""
import re

import sqlglot
from sqlglot import exp

from sqlkit import (
    Schema, add_join, aliases, canon, close_name, has_aggregate, mentions,
    parse, question_lower, render, select_items, tables_of,
)

AGG_NAMES = {"count", "sum", "avg", "min", "max", "total"}


class Ctx:
    def __init__(self, schema, example, question, ordered):
        self.schema = Schema(schema)
        self.example = example or {}
        self.labels = [str(c) for c in (example or {}).get("columns", [])]
        self.row_count = (example or {}).get("row_count", 0)
        self.question = question or ""
        self.q = question_lower(self.question)
        self.ordered = bool(ordered)

    # ---- question cues -------------------------------------------------
    def cue(self, *patterns):
        return any(re.search(p, self.q) for p in patterns)

    @property
    def wants_distinct(self):
        return self.cue(r"\b(distinct|different|unique)\b")

    @property
    def wants_order(self):
        return self.cue(r"\b(order|ordered|alphabetical|sort|ascending|descending|rank)\b")

    @property
    def superlative(self):
        return self.cue(r"\b(most|least|largest|smallest|highest|lowest|top|first|last|"
                        r"oldest|youngest|newest|earliest|latest|maximum|minimum|greatest)\b")

    @property
    def descending(self):
        return self.cue(r"\b(most|largest|highest|top|oldest|newest|latest|maximum|greatest|descending)\b")

    @property
    def negation(self):
        return self.cue(r"\b(never|not|without|except|excluding|no)\b")

    @property
    def negative_cue(self):
        return self.cue(r"\b(never|without|except|excluding)\b")

    @property
    def both(self):
        return self.cue(r"\bboth\b|\ball of\b|\band also\b")

    @property
    def either(self):
        return self.cue(r"\beither\b|\bor\b")

    @property
    def threshold(self):
        match = re.search(r"\b(at least|at most|more than|less than|fewer than|greater than|"
                          r"no more than|no less than|exactly)\s+(\d+|one|two|three|four|five|"
                          r"six|seven|eight|nine|ten)\b", self.q)
        return match.group(0) if match else None

    @property
    def average(self):
        return self.cue(r"\b(average|avg|mean)\b|\bthan average\b")

    @property
    def top_n(self):
        match = re.search(r"\b(top|first|last)\s+(\d+|one|two|three|four|five|six|seven|eight|"
                          r"nine|ten)\b", self.q)
        return match.group(2) if match else None


WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def as_number(text):
    if text is None:
        return None
    if text.isdigit():
        return int(text)
    return WORD_NUMBERS.get(text.lower())


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _emit(out, tree, family, bonus=0.0):
    if tree is None:
        return
    sql = render(tree)
    if sql:
        out.append((sql, family, bonus))


def _distinct(tree, on):
    clone = tree.copy()
    if not isinstance(clone, exp.Select):
        return None
    clone.set("distinct", exp.Distinct() if on else None)
    return clone


def _where_conjuncts(tree):
    where = tree.args.get("where")
    if not where:
        return None
    cond = where.this
    parts = list(cond.flatten()) if isinstance(cond, exp.And) else [cond]
    return parts


def _set_where(tree, conjuncts):
    clone = tree.copy()
    if not conjuncts:
        clone.set("where", None)
    else:
        combined = conjuncts[0]
        for part in conjuncts[1:]:
            combined = exp.And(this=combined, expression=part)
        clone.set("where", exp.Where(this=combined))
    return clone


def _copy_expressions(items):
    return [item.copy() for item in items]


# ---------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------
def rule_projection(tree, ctx, out):
    """Align the SELECT list with the public example headers."""
    if not ctx.labels or not isinstance(tree, exp.Select):
        return
    items = select_items(tree)
    if not items:
        return
    alias_map = aliases(tree)
    built = []
    for label in ctx.labels:
        exact = [item for item in items if item.alias_or_name.lower() == label.lower()]
        if exact:
            built.append(exact[0].copy())
            continue
        owners = ctx.schema.owners(label)
        owners = [(t, c) for t, c in owners if t in alias_map]
        if len(owners) == 1:
            table, column = owners[0]
            built.append(exp.column(column, table=alias_map[table]))
            continue
        parsed = parse(label)
        if isinstance(parsed, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)):
            resolved = []
            ok = True
            for column in parsed.find_all(exp.Column):
                options = [(t, c) for t, c in ctx.schema.owners(column.name) if t in alias_map]
                if len(options) != 1:
                    ok = False
                    break
                table, real = options[0]
                column.set("this", exp.to_identifier(real))
                column.set("table", exp.to_identifier(alias_map[table]))
                resolved.append(real)
            if ok:
                built.append(parsed)
                continue
        return
    clone = tree.copy()
    clone.set("expressions", built)
    _emit(out, clone, "projection", 1.2)
    if not has_aggregate(clone):
        _emit(out, _distinct(clone, True), "projection_distinct", 1.0)


def rule_projection_order(tree, ctx, out):
    if not ctx.labels or not isinstance(tree, exp.Select):
        return
    items = select_items(tree)
    names = [item.alias_or_name.lower() for item in items]
    wanted = [label.lower() for label in ctx.labels]
    if len(items) != len(ctx.labels) or sorted(names) != sorted(wanted):
        return
    if names == wanted:
        return
    order = [names.index(label) for label in wanted]
    clone = tree.copy()
    clone.set("expressions", [items[index].copy() for index in order])
    _emit(out, clone, "projection_order", 0.8)


def rule_distinct(tree, ctx, out):
    if not isinstance(tree, exp.Select):
        return
    current = bool(tree.args.get("distinct"))
    if ctx.wants_distinct and not current:
        _emit(out, _distinct(tree, True), "distinct_on", 1.0)
    if not ctx.wants_distinct and current and not has_aggregate(tree):
        _emit(out, _distinct(tree, False), "distinct_off", 0.4)


def rule_order(tree, ctx, out):
    if not isinstance(tree, exp.Select):
        return
    order = tree.args.get("order")
    if order and order.expressions:
        current_desc = bool(order.expressions[0].args.get("desc"))
        if current_desc != ctx.descending:
            clone = tree.copy()
            for item in clone.args["order"].expressions:
                item.set("desc", ctx.descending)
            _emit(out, clone, "order_direction", 0.9)


def rule_limit(tree, ctx, out):
    if not isinstance(tree, exp.Select):
        return
    have = tree.args.get("limit")
    n = as_number(ctx.top_n)
    target = None
    if n is not None:
        target = n
    elif ctx.superlative and ctx.row_count == 1:
        target = 1
    elif ctx.superlative and ctx.row_count >= 1 and not tree.args.get("group"):
        target = 1
    if target is None:
        return
    if have is None:
        clone = tree.copy()
        clone.set("limit", exp.Limit(expression=exp.Literal.number(target)))
        _emit(out, clone, "limit_add", 1.1)
    else:
        try:
            current = int(have.expression.name)
        except Exception:  # noqa: BLE001
            current = None
        if current != target:
            clone = tree.copy()
            clone.set("limit", exp.Limit(expression=exp.Literal.number(target)))
            _emit(out, clone, "limit_set", 0.8)


def rule_order_aggregate(tree, ctx, out):
    """'most/least common X' -> GROUP BY X ORDER BY COUNT(*) DESC LIMIT n."""
    if not isinstance(tree, exp.Select):
        return
    if tree.args.get("order") or not ctx.superlative:
        return
    items = select_items(tree)
    if not items or has_aggregate(tree):
        return
    item = items[0]
    if not isinstance(item, (exp.Column, exp.Alias)):
        return
    clone = tree.copy()
    clone.set("expressions", [item.copy()])
    clone.set("group", exp.Group(expressions=[item.copy()]))
    clone.set("order", exp.Order(expressions=[exp.Ordered(
        this=exp.Count(this=exp.Star()), desc=ctx.descending)]))
    if ctx.row_count == 1 or as_number(ctx.top_n) == 1:
        clone.set("limit", exp.Limit(expression=exp.Literal.number(1)))
    elif as_number(ctx.top_n):
        clone.set("limit", exp.Limit(expression=exp.Literal.number(as_number(ctx.top_n))))
    _emit(out, clone, "order_aggregate", 1.0)


def rule_group(tree, ctx, out):
    if not isinstance(tree, exp.Select):
        return
    items = select_items(tree)
    if not items or tree.args.get("group") or not has_aggregate(tree):
        return
    plain = [item for item in items
             if not isinstance(item, exp.AggFunc)
             and not (isinstance(item, exp.Alias) and isinstance(item.this, exp.AggFunc))]
    if plain:
        clone = tree.copy()
        clone.set("group", exp.Group(expressions=_copy_expressions(plain)))
        _emit(out, clone, "group_add", 0.9)


def rule_count(tree, ctx, out):
    if not isinstance(tree, exp.Select):
        return
    changed = False
    clone = tree.copy()
    for node in clone.find_all(exp.Count):
        if isinstance(node.this, exp.Star):
            node.set("this", exp.Distinct(expressions=[exp.column("id")]))
            changed = True
        elif isinstance(node.this, exp.Distinct):
            node.replace(exp.Count(this=exp.Star()))
            changed = True
    if changed:
        _emit(out, clone, "count_choice", 0.5)


def rule_joins(tree, ctx, out):
    if not isinstance(tree, exp.Select):
        return
    joins = list(tree.args.get("joins") or [])
    if not joins:
        return
    bound = aliases(tree)
    refs = {}
    for column in tree.find_all(exp.Column):
        if column.table:
            refs.setdefault(column.table.lower(), set()).add(column.name.lower())
    # drop a join whose alias is never referenced and which is a leaf
    for index, join in enumerate(joins):
        name = (join.this.alias_or_name or "").lower()
        if name and name not in refs:
            clone = tree.copy()
            clone.set("joins", [j.copy() for k, j in enumerate(joins) if k != index])
            _emit(out, clone, "join_drop", 0.9)
    # replace a non-FK ON condition with the declared FK between the pair
    for index, join in enumerate(joins):
        on = join.args.get("on")
        right = (join.this.alias_or_name or "").lower()
        if right not in bound:
            continue
        pair = ctx.schema.fk_join(list(bound.values())[0], bound[right])
        if pair is None:
            pair = ctx.schema.fk_join(bound[right], list(bound.values())[0])
        if pair is None:
            continue
        left_table, left_col, right_table, right_col = pair
        left_alias = next((a for a, t in bound.items() if t == left_table), None)
        if not left_alias:
            continue
        clone = tree.copy()
        clone.args["joins"][index].set("on", exp.EQ(
            this=exp.column(left_col, table=left_alias),
            expression=exp.column(right_col, table=bound[right])))
        _emit(out, clone, "join_fk", 0.7)
        break
    # add a missing relation for a table referenced by the question but absent
    present = set(aliases(tree).values())
    referenced = [table for table in ctx.schema.tables
                  if table not in present and table in ctx.q]
    for table in referenced:
        anchor = next(iter(present), None)
        if not anchor:
            continue
        path = ctx.schema.fk_path(anchor, table)
        if not path or len(path) < 2:
            continue
        clone = tree.copy()
        for index in range(len(path) - 1):
            pair = ctx.schema.fk_join(path[index], path[index + 1])
            if not pair:
                clone = None
                break
            _src, src_col, dst, dst_col = pair
            bound_now = aliases(clone)
            src_alias = next((a for a, t in bound_now.items() if t.startswith(path[index])), None)
            dst_alias = next((a for a, t in bound_now.items() if t.startswith(dst)), None)
            if not src_alias:
                clone = None
                break
            if dst_alias:
                continue
            clone = add_join(clone, src_alias, dst, src_col, dst_col)
        _emit(out, clone, "join_add", 0.6)


def rule_left_inner(tree, ctx, out):
    if not isinstance(tree, exp.Select):
        return
    if not ctx.cue(r"\b(how many|count|number of)\b"):
        return
    clone = tree.copy()
    changed = False
    for join in clone.find_all(exp.Join):
        if str(join.args.get("side") or "").upper() == "LEFT":
            join.set("side", None)
            changed = True
    if changed:
        _emit(out, clone, "left_inner", 0.6)


def rule_intersect_both(tree, ctx, out):
    """'both A and B' -> INTERSECT of the two filtered halves."""
    if not isinstance(tree, exp.Select) or not ctx.both:
        return
    parts = _where_conjuncts(tree)
    if parts and len(parts) >= 2:
        left = _set_where(tree, [parts[0]])
        right = _set_where(tree, parts[1:])
        if left is not None and right is not None:
            _emit(out, exp.Intersect(this=left, expression=right, distinct=True),
                  "intersect_both", 1.3)
        return
    if parts and len(parts) == 1 and isinstance(parts[0], exp.In):
        in_clause = parts[0]
        if len(in_clause.expressions) >= 2:
            branches = []
            for literal in in_clause.expressions[:2]:
                branch = _set_where(tree, [exp.EQ(this=in_clause.this.copy(),
                                                 expression=literal.copy())])
                if branch is not None:
                    branches.append(branch)
            if len(branches) == 2:
                _emit(out, exp.Intersect(this=branches[0], expression=branches[1],
                                         distinct=True), "intersect_both_in", 1.3)


def rule_union_either(tree, ctx, out):
    if not isinstance(tree, exp.Select) or not ctx.either or ctx.both:
        return
    parts = _where_conjuncts(tree)
    if not parts:
        return
    ors = []
    for part in parts:
        if isinstance(part, exp.Or):
            ors.extend([part.this, part.expression])
    if not ors:
        return
    branches = [_set_where(tree, [part]) for part in ors]
    if any(branch is None for branch in branches):
        return
    combined = branches[0]
    for branch in branches[1:]:
        combined = exp.Union(this=combined, expression=branch, distinct=True)
    _emit(out, combined, "union_either", 1.0)


def rule_negation(tree, ctx, out):
    """Predicate-flip and anti-join variants for negation cues."""
    if not isinstance(tree, exp.Select) or not ctx.negative_cue:
        return
    parts = _where_conjuncts(tree)
    if not parts:
        return
    flipped = []
    changed = False
    for part in parts:
        if isinstance(part, exp.EQ) and isinstance(part.expression, exp.Literal):
            flipped.append(exp.NEQ(this=part.this.copy(), expression=part.expression.copy()))
            changed = True
        elif isinstance(part, exp.NEQ):
            flipped.append(exp.EQ(this=part.this.copy(), expression=part.expression.copy()))
            changed = True
        elif isinstance(part, exp.In) and not isinstance(part, exp.Not):
            flipped.append(exp.Not(this=part.copy()))
            changed = True
        else:
            flipped.append(part.copy())
    if changed:
        _emit(out, _set_where(tree, flipped), "negation_flip", 0.9)
    # Anti-join: swap an inner join for a LEFT join plus IS NULL on its key.
    joins = list(tree.args.get("joins") or [])
    bound = aliases(tree)
    for index, join in enumerate(joins):
        right = (join.this.alias_or_name or "").lower()
        real = bound.get(right, right)
        candidates = ctx.schema.columns(real)
        if not candidates:
            continue
        key = None
        for name in candidates:
            if name.lower() in ("id", real + "_id") or name.lower().endswith("_id"):
                key = name
                break
        key = key or candidates[0]
        clone = tree.copy()
        clone.args["joins"][index].set("side", "LEFT")
        clone.set("where", exp.Where(this=exp.Is(
            this=exp.column(key, table=right), expression=exp.Null())))
        _emit(out, clone, "anti_join", 1.1)
        break


def rule_threshold(tree, ctx, out):
    """'at least N ...' -> GROUP BY entity + HAVING COUNT(...) comparison."""
    if not isinstance(tree, exp.Select) or not ctx.threshold:
        return
    number = as_number(re.search(r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)",
                                 ctx.threshold).group(1))
    if number is None:
        return
    comparator = ">=" if "least" in ctx.threshold else "<=" if "most" in ctx.threshold else ">"
    if "more than" in ctx.threshold or "greater than" in ctx.threshold:
        comparator = ">"
    if "less than" in ctx.threshold or "fewer than" in ctx.threshold:
        comparator = "<"
    items = select_items(tree)
    if not items or has_aggregate(tree):
        return
    key = None
    for item in items:
        if isinstance(item, exp.Column):
            key = item
            break
    if key is None:
        return
    clone = tree.copy()
    clone.set("group", exp.Group(expressions=[key.copy()]))
    func = {">=": exp.GTE, "<=": exp.LTE, ">": exp.GT, "<": exp.LT}[comparator]
    clone.set("having", exp.Having(expression=func(
        this=exp.Count(this=exp.Star()), expression=exp.Literal.number(number))))
    _emit(out, clone, "having_threshold", 1.4)


def rule_average(tree, ctx, out):
    """'... than average' -> compare against an average (grouped or scalar)."""
    if not isinstance(tree, exp.Select) or not ctx.average:
        return
    items = select_items(tree)
    if tree.args.get("group") and not tree.args.get("having"):
        target = next((item for item in items if isinstance(item, (exp.Column, exp.Alias))), None)
        if target is not None:
            column = target.this if isinstance(target, exp.Alias) else target
            if isinstance(column, exp.Column):
                clone = tree.copy()
                clone.set("having", exp.Having(expression=exp.GT(
                    this=column.copy(), expression=exp.Avg(this=column.copy()))))
                _emit(out, clone, "average_having", 1.3)
        return
    parts = _where_conjuncts(tree)
    if not parts:
        return
    for index, part in enumerate(parts):
        if not isinstance(part, (exp.GT, exp.LT, exp.GTE, exp.LTE)):
            continue
        column = part.this
        if not isinstance(column, exp.Column):
            continue
        if isinstance(part.expression, exp.Avg) or part.find(exp.Subquery):
            continue
        source = column.table or (tables_of(tree)[0] if tables_of(tree) else None)
        if not source:
            continue
        subquery = exp.select(exp.Avg(this=column.copy())).from_(exp.to_table(source)).subquery()
        replacement = type(part)(this=column.copy(), expression=subquery)
        conjuncts = [other.copy() for k, other in enumerate(parts) if k != index]
        _emit(out, _set_where(tree, [replacement] + conjuncts), "average_where", 1.3)
        break


def rule_alphabetical(tree, ctx, out):
    if not isinstance(tree, exp.Select) or not ctx.cue(r"alphabetical"):
        return
    items = select_items(tree)
    target = next((item for item in items if isinstance(item, (exp.Column, exp.Alias))), None)
    if target is None:
        return
    order = ctx.cue(r"descending")
    clone = tree.copy()
    clone.set("order", exp.Order(expressions=[exp.Ordered(this=target.copy(), desc=order)]))
    _emit(out, clone, "alphabetical", 1.1)


def rule_column_fix(tree, ctx, out):
    """Repair unknown column names against the schema; qualify ambiguous ones."""
    if not isinstance(tree, exp.Select):
        return
    bound = aliases(tree)
    clone = None
    for column in tree.find_all(exp.Column):
        name = column.name.lower()
        if name in ctx.schema.by_column:
            continue
        options = []
        for table in bound.values():
            options.extend(ctx.schema.columns(table))
        fixed = close_name(name, list({c.lower() for c in options}))
        if not fixed:
            continue
        if clone is None:
            clone = tree.copy()
            target = list(clone.find_all(exp.Column))[
                list(tree.find_all(exp.Column)).index(column)]
            targets = [(t, c) for t, c in ctx.schema.by_column.get(fixed, []) if t in bound]
            if len(targets) == 1:
                target.set("this", exp.to_identifier(targets[0][1]))
                target.set("table", exp.to_identifier(
                    next(a for a, t in bound.items() if t == targets[0][0])))
    if clone is not None:
        _emit(out, clone, "column_fix", 0.7)


def rule_literal_case(tree, ctx, out):
    if not isinstance(tree, exp.Select):
        return
    clone = None
    for literal in tree.find_all(exp.Literal):
        if not literal.is_string:
            continue
        value = literal.name
        alternatives = {value.lower(), value.upper(), value.capitalize(), value.title()}
        alternatives.discard(value)
        if not alternatives:
            continue
        clone = tree.copy()
        for alt in alternatives:
            variant = tree.copy()
            for target in variant.find_all(exp.Literal):
                if target.is_string and target.name == value:
                    target.set("this", exp.Literal.string(alt))
            _emit(out, variant, "literal_case", 0.3)


def rule_single_table(tree, ctx, out):
    """Collapse to a one-table query when every reference resolves to one table."""
    if not isinstance(tree, exp.Select) or not tree.args.get("joins"):
        return
    bound = aliases(tree)
    used = {column.table.lower() for column in tree.find_all(exp.Column) if column.table}
    if len(used) != 1:
        return
    keep = next(iter(used))
    real = bound.get(keep, keep)
    if not ctx.schema.has_table(real):
        return
    clone = tree.copy()
    clone.set("joins", None)
    clone.set("from", exp.From(this=exp.to_table(real)))
    for column in clone.find_all(exp.Column):
        column.set("table", None)
    _emit(out, clone, "single_table", 0.5)


def rule_negation_except(tree, ctx, out):
    """'never X' -> (all rows) EXCEPT (rows satisfying X)."""
    if not isinstance(tree, exp.Select) or not ctx.negative_cue:
        return
    parts = _where_conjuncts(tree)
    if not parts:
        return
    filtered = _set_where(tree, [part.copy() for part in parts])
    unfiltered = _set_where(tree, [])
    if filtered is None or unfiltered is None:
        return
    left = unfiltered.copy()
    right = filtered.copy()
    for side in (left, right):
        side.set("order", None)
        side.set("limit", None)
    _emit(out, exp.Except(this=left, expression=right, distinct=True), "negation_except", 1.3)


def rule_average_grouped(tree, ctx, out):
    """'older than average for each group' -> threshold against an average."""
    if not isinstance(tree, exp.Select) or not ctx.average:
        return
    parts = _where_conjuncts(tree) or []
    # Prefer a measured column already present in the query (e.g. AVG(Age)).
    measured = None
    for aggregate in tree.find_all(exp.Avg):
        column = aggregate.this
        if isinstance(column, exp.Column):
            measured = column
            break
    if tree.args.get("group") and not tree.args.get("having") and measured is not None:
        source = measured.table or (tables_of(tree)[0] if tables_of(tree) else None)
        if source:
            subquery = exp.select(exp.Avg(this=measured.copy())).from_(exp.to_table(source)).subquery()
            clone = tree.copy()
            condition = exp.GT(this=measured.copy(), expression=subquery)
            if parts:
                clone = _set_where(clone, parts + [condition])
            else:
                clone = _set_where(clone, [condition])
            _emit(out, clone, "average_grouped", 1.3)
    for index, part in enumerate(parts):
        if not isinstance(part, (exp.GT, exp.LT, exp.GTE, exp.LTE)):
            continue
        column = part.this
        if not isinstance(column, exp.Column):
            continue
        if isinstance(part.expression, exp.Avg) or part.find(exp.Subquery):
            continue
        source = column.table or (tables_of(tree)[0] if tables_of(tree) else None)
        if not source:
            continue
        subquery = exp.select(exp.Avg(this=column.copy())).from_(exp.to_table(source)).subquery()
        replacement = type(part)(this=column.copy(), expression=subquery)
        conjuncts = [other.copy() for k, other in enumerate(parts) if k != index]
        _emit(out, _set_where(tree, [replacement] + conjuncts), "average_grouped", 1.2)
        break


def rule_qualify(tree, ctx, out):
    """Qualify unqualified column references that have exactly one owner in scope."""
    if not isinstance(tree, exp.Select):
        return
    bound = set(aliases(tree).values())
    clone = None
    source_columns = list(tree.find_all(exp.Column))
    for column in source_columns:
        if column.table or not column.name:
            continue
        owners = [(table, name) for table, name in ctx.schema.owners(column.name)
                  if table in bound]
        if len(owners) != 1:
            continue
        table, name = owners[0]
        if clone is None:
            clone = tree.copy()
        target = list(clone.find_all(exp.Column))[source_columns.index(column)]
        target.set("this", exp.to_identifier(name))
        for alias, real in aliases(clone).items():
            if real == table:
                target.set("table", exp.to_identifier(alias))
                break
    if clone is not None:
        _emit(out, clone, "qualify", 0.9)


def rule_literal_like(tree, ctx, out):
    """Text-column equality against a number/time gets prefix LIKE variants."""
    if not isinstance(tree, exp.Select):
        return
    for part in _where_conjuncts(tree) or []:
        if not isinstance(part, exp.EQ) or not isinstance(part.expression, exp.Literal):
            continue
        if not part.expression.is_string:
            continue
        value = part.expression.name
        if not re.fullmatch(r"\d{1,4}", value):
            continue
        for pattern in (f"{value}:%", f"{value} %", f"%{value}:%"):
            clone = tree.copy()
            where = clone.args.get("where")
            target = where.this
            if isinstance(target, exp.EQ):
                target.replace(exp.Like(this=target.this.copy(),
                                        expression=exp.Literal.string(pattern)))
                _emit(out, clone, "literal_like", 0.8)
            break
        break


RULES = [
    rule_projection,
    rule_projection_order,
    rule_distinct,
    rule_intersect_both,
    rule_union_either,
    rule_threshold,
    rule_average,
    rule_average_grouped,
    rule_order_aggregate,
    rule_limit,
    rule_order,
    rule_group,
    rule_alphabetical,
    rule_negation,
    rule_negation_except,
    rule_qualify,
    rule_literal_like,
    rule_joins,
    rule_left_inner,
    rule_count,
    rule_column_fix,
    rule_literal_case,
    rule_single_table,
]

# Families that only make sense for one base; used for ranking bonuses.
FAMILY_BONUS = {
    "projection": 2.2, "projection_distinct": 2.0, "having_threshold": 1.8,
    "intersect_both": 1.6, "order_aggregate": 1.5, "average_having": 1.5,
    "average_where": 1.4, "average_grouped": 1.5, "negation_except": 1.5,
    "union_either": 1.2, "negation_flip": 1.0, "anti_join": 1.0,
    "limit_add": 1.0, "limit_set": 0.6, "distinct_on": 0.9, "qualify": 0.9,
    "order_direction": 0.8, "group_add": 0.8, "join_drop": 0.7, "join_fk": 0.5,
    "alphabetical": 0.9, "column_fix": 0.4, "literal_case": 0.2, "literal_like": 0.8,
}


def variants(base_sql, ctx):
    """Return list of (sql, family, bonus) derived from one base query."""
    tree = parse(base_sql)
    if tree is None or not isinstance(tree, (exp.Select, exp.SetOperation)):
        return []
    out = []
    for rule in RULES:
        try:
            rule(tree, ctx, out)
        except Exception:  # noqa: BLE001
            continue
    if isinstance(tree, exp.SetOperation):
        for rule in (rule_intersect_both, rule_union_either):
            try:
                rule(tree, ctx, out)
            except Exception:  # noqa: BLE001
                continue
    seen = set()
    result = []
    for sql, family, bonus in out:
        key = canon(sql)
        if key in seen:
            continue
        seen.add(key)
        result.append((sql, family, bonus))
    return result
