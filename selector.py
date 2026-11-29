"""Learned selection model over verified candidates.

The model is fitted on training-split beams whose label is correctness on all
three training grading instances. Features describe the candidate, its beam
metadata, its agreement with the independent fixed hints, and its consensus with
the other verified candidates for the same task.
"""
import json
import math
import os
import re

import sqlglot
from sqlglot import exp

STATE = {"data": None}

PREDICATE = re.compile(r"([a-z_][a-z0-9_]*)\s*(?:=|!=|<>)\s*['\"]([^'\"]+)['\"]", re.I)


def tokens(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    return [part.lower() for part in re.split(r"[^A-Za-z0-9]+", text) if part]


def canon(sql):
    try:
        return sqlglot.parse_one(sql, read="sqlite").sql(dialect="sqlite").lower()
    except Exception:  # noqa: BLE001
        return " ".join((sql or "").split()).lower()


def signature(sql):
    return {(column.lower(), value.lower()) for column, value in PREDICATE.findall(sql or "")}


def similarity(a, b):
    ta, tb = set(tokens(a)), set(tokens(b))
    union = ta | tb
    return len(ta & tb) / len(union) if union else 0.0


def structure(sql):
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:  # noqa: BLE001
        return {"tables": 0.0, "joins": 0.0, "subqueries": 0.0, "width": 0,
                "distinct": 0.0, "group": 0.0, "order": 0.0, "limit": 0.0,
                "agg": 0.0, "star": 0.0, "setop": 0.0, "length": len(sql or "") / 2000.0}
    return {
        "tables": min(len({t.name.lower() for t in tree.find_all(exp.Table) if t.name}), 6) / 6.0,
        "joins": min(len(list(tree.find_all(exp.Join))), 6) / 6.0,
        "subqueries": min(len(list(tree.find_all(exp.Subquery))), 4) / 4.0,
        "width": len(tree.expressions) if hasattr(tree, "expressions") else 0,
        "distinct": 1.0 if tree.args.get("distinct") else 0.0,
        "group": 1.0 if tree.args.get("group") else 0.0,
        "order": 1.0 if tree.args.get("order") else 0.0,
        "limit": 1.0 if tree.args.get("limit") else 0.0,
        "agg": 1.0 if tree.find(exp.AggFunc) is not None else 0.0,
        "star": 1.0 if any(isinstance(item, exp.Star) for item in getattr(tree, "expressions", [])) else 0.0,
        "setop": 1.0 if isinstance(tree, exp.SetOperation) else 0.0,
        "length": min(len(sql or ""), 2000) / 2000.0,
    }


MAX_BEAMS = 6
FEATURE_NAMES = (["bias", "ranked_branch", "rank", "beam_score", "check_order",
                  "n_matched", "hint_match", "hint_conflict", "consensus", "draft_sim",
                  "width_ok", "width_gap", "cue_distinct", "cue_extreme", "cue_setop",
                  "cue_threshold", "tables", "joins", "subqueries", "width",
                  "has_distinct", "has_group", "has_order", "has_limit", "has_agg",
                  "has_star", "has_setop", "sql_len"])


def load():
    if STATE["data"] is not None:
        return STATE["data"]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "selector.json")
    if not os.path.exists(path):
        STATE["data"] = {}
        return STATE["data"]
    with open(path, encoding="utf-8") as handle:
        STATE["data"] = json.load(handle)
    return STATE["data"]


def candidate_features(task, candidate, check_order, matched_keys):
    sql = candidate.get("sql", "")
    question = (task.get("question") or "").lower()
    q = " " + question + " "
    hints = task.get("hints") or []
    hint_sigs = [signature(hint) for hint in hints if signature(hint)]
    sig = signature(sql)
    best_match = best_conflict = 0
    for hint in hint_sigs:
        match = len(sig & hint)
        conflict = 0
        for column, literal in sig:
            if (column, literal) in hint:
                continue
            if any(other_literal == literal and other_column != column
                   for other_column, other_literal in hint):
                conflict += 1
            elif any(other_column == column and other_literal != literal
                     for other_column, other_literal in hint):
                conflict += 1
        if match - conflict > best_match - best_conflict:
            best_match, best_conflict = match, conflict
    key = canon(sql)
    consensus = max((similarity(sql, other) for other in (matched_keys or set()) if canon(other) != key),
                    default=0.0)
    draft_sim = similarity(sql, task.get("draft") or "")
    geometry = structure(sql)
    width = geometry["width"]
    expected = len(task.get("example_columns") or [])
    branch_ranked = 1.0 if candidate.get("branch") == "ranked" else 0.0
    rank = candidate.get("rank", 0)
    score = candidate.get("score")
    features = [
        1.0,
        branch_ranked,
        rank / 3.0,
        math.tanh(score) if score is not None else 0.0,
        check_order / MAX_BEAMS,
        len(matched_keys or []) / MAX_BEAMS,
        best_match / 4.0,
        best_conflict / 4.0,
        consensus,
        draft_sim,
        1.0 if width == expected else 0.0,
        abs(width - expected) / 3.0,
        1.0 if re.search(r"\b(distinct|different|unique)\b", q) else 0.0,
        1.0 if re.search(r"\b(top|first|last|most|least|largest|smallest|highest|lowest)\b", q) else 0.0,
        1.0 if re.search(r"\b(both|never|without|except|either)\b", q) else 0.0,
        1.0 if re.search(r"\b(at least|at most|more than|less than)\b", q) else 0.0,
    ]
    features += [geometry["tables"], geometry["joins"], geometry["subqueries"],
                 geometry["width"], geometry["distinct"], geometry["group"],
                 geometry["order"], geometry["limit"], geometry["agg"],
                 geometry["star"], geometry["setop"], geometry["length"]]
    return features


def score(task, candidate, check_order, matched_keys):
    data = load()
    weights = data.get("weights")
    if not weights:
        return None
    vector = candidate_features(task, candidate, check_order, matched_keys)
    value = data.get("bias", 0.0)
    for weight, feature in zip(weights, vector):
        value += weight * feature
    return float(value)
