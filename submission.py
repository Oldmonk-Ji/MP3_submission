"""Feedback-gated T5 SQL repair agent (v5).

Prologue: check the draft, read the fixed hints, read the schema.
Two T5 prompt branches (original and question-ranked schema order) give up to
six candidates. The controller checks the four strongest model candidates
without stopping early, then one structural repair / fixed-hint candidate, and
submits the verified candidate with the best evidence: beam priority plus
agreement between its (column, literal) predicates and the independent fixed
hints. When nothing verifies it submits the best unchecked fallback (never a
candidate that already failed the public check).

Model output is only ever a candidate: it is parsed as a single read-only
SELECT and executed solely through the official tools.
"""
import json
import re

from t5_model import generate

from rules import Ctx, variants as cue_variants
from projection_repair import projection_variants
from repairs import extra_variants
from gap_repairs import gap_variants
from error_repair import repair_error
import selector
from probe import build_probe, parse_feedback
from sqlkit import canon, parse

PREDICATE = re.compile(r"([a-z_][a-z0-9_]*)\s*(?:=|!=|<>)\s*['\"]([^'\"]+)['\"]", re.I)


def first_observation(history, tool):
    """Return the observation of the first occurrence of a tool call."""
    for event in history:
        if event["tool"] == tool:
            return event["observation"]
    return None


def predicate_signature(sql):
    """Set of (column, literal) equality predicates, case-folded."""
    try:
        return {(column.lower(), value.lower())
                for column, value in PREDICATE.findall(sql or "")}
    except Exception:  # noqa: BLE001
        return set()


class Agent:
    def __init__(self, config=None):
        self.config = config or {}
        self.use_hints = bool(self.config.get("use_hints", True))
        self.model_beams = int(self.config.get("model_beams", 3))
        self.beam_checks = int(self.config.get("beam_checks", 3))
        self.use_probe = bool(self.config.get("probe", True))
        self.submit_first = bool(self.config.get("submit_first", True))
        self.repair_last_beam = bool(self.config.get("repair_last_beam", False))
        self.repair_checks = int(self.config.get("repair_checks", 1))
        self.match_weight = float(self.config.get("match_weight", 20.0))
        self.conflict_weight = float(self.config.get("conflict_weight", 10.0))
        self.pool = None
        self.model_order = None
        self.repair_order = None
        self.fallback_order = None
        self.dyn = []
        self.hint_signatures = []
        self.values = {}
        self.probe = None
        self.probe_done = False
        self.probe_used = False

    # -- tool protocol ---------------------------------------------------
    def act(self, observation):
        history = observation["history"]
        step = len(history)
        if step == 0:
            action = dict(tool="check")
            action["sql"] = observation["issue_sql"]
            return action
        if step == 1 and self.use_hints:
            return {"tool": "repair_hint"}
        if len(history) == (2 if self.use_hints else 1):
            return {"tool": "schema"}
        schema_step = 3 if self.use_hints else 2
        if not self.probe_done and self.use_probe:
            if self.probe is None:
                schema = first_observation(history, "schema") or []
                built = build_probe(schema, observation["task"]["question"])
                if built:
                    self.probe = built
                    self.probe_used = True
                    return {"tool": "execute", "sql": built["sql"]}
                self.probe_done = True
            else:
                feedback = history[-1]["observation"]
                self.values = parse_feedback(feedback, observation["task"]["question"],
                                             self.probe["columns"])
                self.probe_done = True
        if self.pool is None:
            self.build_plan(observation)
        self.enqueue_error_repairs(observation)
        # First verified candidate wins (the draft itself is only a fallback).
        if self.submit_first and len(history) >= 2:
            last = history[-1]
            if (last.get("tool") == "check"
                    and last["observation"].get("matches_example")
                    and canon(last["sql"]) != canon(observation["issue_sql"])):
                return {"tool": "submit", "sql": last["sql"]}
        checked = {canon(event["sql"]) for event in history if event["tool"] == "check"}
        if observation["remaining"] > 0:
            for sql in self.dyn:
                if canon(sql) not in checked:
                    return {"tool": "check", "sql": sql}
            for candidate in self.model_order:
                if canon(candidate["sql"]) not in checked:
                    return {"tool": "check", "sql": candidate["sql"]}
            for candidate in self.repair_order[: self.repair_checks]:
                if canon(candidate["sql"]) not in checked:
                    return {"tool": "check", "sql": candidate["sql"]}
        return {"tool": "submit", "sql": self.choose(observation)}

    # -- planning --------------------------------------------------------
    def build_plan(self, observation):
        history = observation["history"]
        draft = observation["issue_sql"]
        question = observation["task"]["question"]
        example = observation["example"]
        ordered = observation.get("ordered", False)
        hints = first_observation(history, "repair_hint") or []
        schema = first_observation(history, "schema") or []
        ctx = Ctx(schema, example, question, ordered)
        self.ctx = ctx
        self.schema = schema
        self.draft = draft
        self.hint_keys = {canon(hint) for hint in hints}
        self.hint_signatures = [signature for signature in
                                (predicate_signature(hint) for hint in hints) if signature]

        model_candidates = generate(question, observation["task"]["id"], schema,
                                    draft=draft, hints=hints, values=self.values,
                                    example_columns=example.get("columns", []),
                                    beams=self.model_beams)

        pool = {}

        def add(sql, family, source, priority, bonus=0.0):
            if not isinstance(sql, str) or not sql.strip():
                return
            key = canon(sql)
            if key in pool:
                return
            pool[key] = {"sql": sql, "family": family, "source": source,
                         "priority": priority, "bonus": bonus}

        # Check order: ranked beam 0 first, then the original-order beams; the
        # original-order prompt is the one whose layout matches the checkpoint's
        # training data once the probed values are attached.
        check_priority = {"ranked": {0: 40, 1: 33, 2: 32},
                          "original": {0: 39, 1: 38, 2: 37}}
        for candidate in model_candidates:
            branch = candidate["branch"]
            priority = check_priority.get(branch, {}).get(candidate["rank"], 30)
            add(candidate["sql"], "model_" + branch, "model", priority)
            entry = pool.get(canon(candidate["sql"]))
            if entry is not None:
                entry["branch"] = candidate["branch"]
                entry["rank"] = candidate["rank"]
                entry["beam_score"] = candidate["score"]

        bases = [(candidate["sql"],
                  "ranked" if candidate["branch"] == "ranked" else "original",
                  candidate["rank"]) for candidate in model_candidates]

        # Repair pool. Projection repairs of the fixed hints come first: on
        # tasks where no model beam verifies, an aligned-projection hint is the
        # single most likely candidate to match the public example. Raw hints
        # follow, then repairs of the model beams.
        expected_width = len(example.get("columns", []))

        def width_of(sql):
            try:
                import sqlglot
                tree = sqlglot.parse_one(sql, read="sqlite")
                return len(tree.expressions) if hasattr(tree, "expressions") else 0
            except Exception:  # noqa: BLE001
                return -1

        def add_repair(sql, family, source, priority, bonus=0.0):
            extra = 2.0 if width_of(sql) == expected_width else 0.0
            add(sql, family, source, priority + extra, bonus)

        for hint in hints:
            variants = []
            try:
                variants = list(projection_variants(hint, example, schema))
            except Exception:  # noqa: BLE001
                variants = []
            for position, new in enumerate(variants):
                add_repair(new, "projection", "hint_derived", 30 - position, 0.6)
            add_repair(hint, "hint", "hint", 27, 0.5)
            for new, family, _bonus in cue_variants(hint, ctx):
                add_repair(new, family, "hint_derived", 24, 0.3)
            try:
                for new, family in extra_variants(hint, example, schema):
                    add_repair(new, family, "hint_derived", 23, 0.2)
            except Exception:  # noqa: BLE001
                pass
            try:
                for new, family in gap_variants(hint, example, schema, question):
                    add_repair(new, family, "hint_derived", 22, 0.2)
            except Exception:  # noqa: BLE001
                pass
        for sql, origin, rank in bases:
            priority = (20 if origin == "ranked" else 16) - rank
            try:
                for position, new in enumerate(projection_variants(sql, example, schema)):
                    add_repair(new, "projection", origin + "_derived", priority - 0.5 * position, 1.0)
                    entry = pool.get(canon(new))
                    if entry is not None:
                        entry["base"] = (origin, rank)
            except Exception:  # noqa: BLE001
                pass
            for new, family, _bonus in cue_variants(sql, ctx):
                add_repair(new, family, origin + "_derived", priority - 1, 0.5)
            try:
                for new, family in extra_variants(sql, example, schema):
                    add_repair(new, family, origin + "_derived", priority - 2, 0.4)
            except Exception:  # noqa: BLE001
                pass
            try:
                for new, family in gap_variants(sql, example, schema, question):
                    add_repair(new, family, origin + "_derived", priority - 2.5, 0.4)
            except Exception:  # noqa: BLE001
                pass
        for new in projection_variants(draft, example, schema):
            add_repair(new, "projection", "draft_derived", 6, 0.2)
        add(draft, "draft", "draft", 1)

        self.pool = pool
        ordered_pool = sorted(pool.values(),
                              key=lambda entry: (entry["priority"], entry["bonus"]),
                              reverse=True)
        model_only = [entry for entry in ordered_pool if entry["source"] == "model"]
        spare = 0 if self.probe_used else 1
        self.model_order = model_only[: self.beam_checks + spare]
        repairs = [entry for entry in ordered_pool if entry["source"] != "model"]
        # Prefer repairing the candidate that was checked last: its failure is the
        # most specific evidence available, and a local repair of it is cheap.
        last_base = None
        if self.model_order:
            last_entry = self.model_order[-1]
            if last_entry.get("branch") is not None:
                last_base = (last_entry["branch"], last_entry.get("rank", 0))
        self.fallback_order = list(repairs)
        if self.repair_last_beam and last_base is not None:
            preferred = [entry for entry in repairs if entry.get("base") == last_base]
            others = [entry for entry in repairs if entry.get("base") != last_base]
            repairs = preferred + others
        self.repair_order = repairs
        return self.model_order

    def enqueue_error_repairs(self, observation):
        history = observation["history"]
        if not history:
            return
        last = history[-1]
        if last.get("tool") not in ("check", "execute"):
            return
        error = last["observation"].get("error")
        if not error or not getattr(self, "schema", None):
            return
        try:
            repaired = repair_error(last["sql"], error, self.schema)
        except Exception:  # noqa: BLE001
            return
        seen = {canon(item) for item in self.dyn}
        for sql, _family in repaired:
            if canon(sql) not in seen:
                seen.add(canon(sql))
                self.dyn.append(sql)

    # -- submission ------------------------------------------------------
    def agreement(self, sql):
        """Agreement of a candidate's predicates with the independent hints."""
        signature = predicate_signature(sql)
        if not signature or not self.hint_signatures:
            return 0.0
        best = 0.0
        for hint in self.hint_signatures:
            matches = len(signature & hint)
            conflicts = 0
            for column, literal in signature:
                if (column, literal) in hint:
                    continue
                if any(other_literal == literal and other_column != column
                       for other_column, other_literal in hint):
                    conflicts += 1
                elif any(other_column == column and other_literal != literal
                         for other_column, other_literal in hint):
                    conflicts += 1
            value = (self.match_weight * matches - self.conflict_weight * conflicts)
            best = max(best, value)
        return best

    def choose(self, observation):
        checked = set()
        matched = []
        draft_sql = self.draft
        for event in observation["history"]:
            if event["tool"] != "check":
                continue
            key = canon(event["sql"])
            checked.add(key)
            if not event["observation"].get("matches_example"):
                continue
            entry = self.pool.get(key, {}) if self.pool else {}
            matched.append({"sql": event["sql"], "entry": entry})
        if matched:
            matched_keys = {item["sql"] for item in matched}
            # The draft is only a fallback: a verified model/repair candidate
            # always outranks it.
            non_draft = [item for item in matched if canon(item["sql"]) != canon(draft_sql)]
            if not non_draft:
                return matched[0]["sql"]
            model_items = [item for item in non_draft
                           if item["entry"].get("source") == "model"]
            task = {"question": observation["task"]["question"],
                    "draft": draft_sql, "hints": sorted(self.hint_keys),
                    "example_columns": self.ctx.labels if self.ctx else []}
            if model_items:
                best = None
                for order, item in enumerate(model_items):
                    entry = item["entry"]
                    candidate = {"sql": item["sql"], "branch": entry.get("branch"),
                                 "rank": entry.get("rank", 0),
                                 "score": entry.get("beam_score")}
                    learned = selector.score(task, candidate, order, matched_keys)
                    evidence = entry.get("priority", 0) + self.agreement(item["sql"])
                    key = (learned if learned is not None else evidence,
                           evidence, len(item["sql"]))
                    if best is None or key > best[0]:
                        best = (key, item["sql"])
                return best[1]
            best = None
            for item in non_draft:
                evidence = item["entry"].get("priority", 0) + self.agreement(item["sql"])
                key = (evidence, len(item["sql"]))
                if best is None or key > best[0]:
                    best = (key, item["sql"])
            return best[1]
        # Nothing verified against the public example. Never re-submit a SQL
        # that already failed that check; prefer the best unchecked repair.
        for entry in self.fallback_order or self.repair_order or []:
            if canon(entry["sql"]) in checked:
                continue
            if entry["source"] in ("draft", "draft_derived"):
                continue
            return entry["sql"]
        return observation["issue_sql"]


def create_agent(checkpoint=None):
    config = {}
    if checkpoint:
        try:
            with open(checkpoint, encoding="utf-8-sig") as handle:
                config = json.load(handle)
        except Exception:  # noqa: BLE001
            config = {}
    return Agent(config)

