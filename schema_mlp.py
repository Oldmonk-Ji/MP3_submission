"""Inference-side schema ordering with the trained encoder + lexical MLP.

The T5 encoder runs once on the original-order prompt. Each table is pooled over
its whole schema segment, each column over the cumulative context from the table
start; the pooled states and lexical/structural cues are scored by the small MLP
fitted on the training split. Tables and columns are re-ordered by score for the
learned-order prompt branch.
"""
import math
import os
import re

import numpy as np

STATE = {"W1": None, "b1": None, "W2": None, "b2": None,
         "enc_mean": None, "enc_std": None, "lex_mean": None, "lex_std": None}

STOP = set("what which who whom whose when where why how many much the a an of in on for to "
           "is are was were be been being do does did list show give find return tell me all "
           "each every per and or not no that this these those with by from as at it its their "
           "there have has had can could should would please".split())
AGGREGATES = {"sum", "total", "average", "avg", "mean", "max", "maximum", "min", "minimum",
              "most", "least", "largest", "smallest", "highest", "lowest", "count", "number"}


def tokens(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    return [part.lower() for part in re.split(r"[^A-Za-z0-9]+", text) if part]


def singular(part):
    if len(part) > 4 and part.endswith("ies"):
        return part[:-3] + "y"
    if len(part) > 3 and part.endswith("es"):
        return part[:-2]
    if len(part) > 3 and part.endswith("s") and not part.endswith("ss"):
        return part[:-1]
    return part


def content_tokens(text):
    return [part for part in tokens(text) if part and part not in STOP]


def norm_tokens(text):
    return [singular(part) for part in tokens(text) if part and part not in STOP]


def normalize(text):
    return " ".join(tokens(text))


def label_token_set(labels):
    out = set()
    for label in labels or []:
        for part in re.findall(r"[a-z_][a-z0-9_]*", str(label).lower()):
            out.add(singular(part))
    return out


def is_numeric(kind):
    text = str(kind or "").lower()
    return any(marker in text for marker in
               ("int", "real", "float", "double", "numeric", "decimal"))


def cosine(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def load():
    if STATE["W1"] is not None:
        return True
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema_mlp.npz")
    if not os.path.exists(path):
        return False
    data = np.load(path)
    for key in STATE:
        STATE[key] = data[key]
    return True


def _score(encoder_vector, lexical):
    enc_mean, enc_std = STATE["enc_mean"], STATE["enc_std"]
    lex_mean, lex_std = STATE["lex_mean"], STATE["lex_std"]
    vector = np.concatenate([(encoder_vector - enc_mean) / enc_std,
                             (np.asarray(lexical, dtype=np.float32) - lex_mean) / lex_std])
    z1 = STATE["W1"].T @ vector.astype(np.float32) + STATE["b1"]
    h = np.maximum(z1, 0.0)
    return float(h @ STATE["W2"] + STATE["b2"])


def order_schema(model, tokenizer, prompt, question, draft, hints, schema, example_labels=None):
    """Return the schema with table/column order set by predicted relevance."""
    if not load():
        return schema
    import torch
    encoded = tokenizer(prompt, return_offsets_mapping=True, return_tensors="pt",
                        truncation=True, max_length=1024)
    offsets = encoded["offset_mapping"][0].tolist()
    with torch.inference_mode():
        hidden = model.encoder(input_ids=encoded["input_ids"],
                               attention_mask=encoded["attention_mask"]).last_hidden_state[0]
    hidden = hidden.float().numpy()

    def pool(char_start, char_end):
        indices = [i for i, (a, b) in enumerate(offsets) if b > char_start and a < char_end and b > a]
        if not indices:
            return None
        return hidden[indices].mean(axis=0)

    question_vector = pool(0, len(question))
    if question_vector is None:
        question_vector = hidden.mean(axis=0)

    question_tokens = set(content_tokens(question))
    question_norm = set(norm_tokens(question))
    question_words = set(tokens(question))
    frequency = {}
    for table in schema:
        for part in content_tokens(table["name"]):
            frequency[part] = frequency.get(part, 0) + 1
        for column in table.get("columns", []):
            for part in content_tokens(column["name"]):
                frequency[part] = frequency.get(part, 0) + 1
    total = max(sum(frequency.values()), 1)
    question_idf = {part: math.log(1 + total / (1 + frequency.get(part, 0)))
                    for part in question_tokens}
    question_joined = " " + " ".join(question_tokens) + " "
    draft_text = normalize(draft)
    hint_text = normalize(" ".join(hints or []))
    label_set = label_token_set(example_labels)
    label_joined = " " + " ".join(label_set) + " "
    aggregate_cue = 1.0 if question_words & AGGREGATES else 0.0

    cursor = len(question) + len(" | database | ")
    table_info = {}
    table_scores = {}
    for table in schema:
        name = table["name"].lower()
        start = cursor + len(f"{name} : ")
        column_spans = []
        for column in table.get("columns", []):
            column_name = str(column["name"]).lower()
            column_spans.append((column_name, start, start + len(column_name)))
            start += len(column_name) + 3
        table_info[name] = (cursor, cursor + len(name), column_spans)
        cursor = start + 3
        parts = content_tokens(name)
        score = sum(question_idf.get(part, 0.0) for part in parts if part in question_tokens)
        if normalize(name) in question_joined:
            score += 2.0
        table_scores[name] = score

    ordered = []
    for table in schema:
        key = table["name"].lower()
        start, end, column_spans = table_info[key]
        segment_end = column_spans[-1][2] + 3 if column_spans else end
        pooled = pool(start, segment_end)
        if pooled is None:
            continue
        parts = content_tokens(table["name"])
        norm_parts = norm_tokens(table["name"])
        hit = sum(1 for part in parts if part in question_tokens)
        norm_hit = sum(1 for part in norm_parts if part in question_norm)
        idf_hit = sum(question_idf.get(part, 0.0) for part in parts if part in question_tokens)
        joined = normalize(table["name"])
        column_label_hit = 1.0 if any(
            singular(str(column["name"]).lower()) in label_set for column in table["columns"]) else 0.0
        lex = [hit / 3.0, idf_hit / 10.0,
               1.0 if joined and joined in question_joined else 0.0,
               hit / len(parts) if parts else 0.0,
               1.0 if joined and joined in draft_text else 0.0,
               1.0 if joined and hint_text and joined in hint_text else 0.0,
               1.0 if key in draft_text else 0.0,
               1.0 if hint_text and key in hint_text else 0.0,
               0.0, 0.0,
               math.log(1 + len(table.get("columns", []))) / 3.0,
               1.0 if table.get("foreign_keys") else 0.0,
               0.0, 0.0, len(parts) / 3.0,
               column_label_hit,
               1.0 if joined and joined in label_joined else 0.0,
               norm_hit / max(len(norm_parts), 1),
               min(len(question), 200) / 200.0,
               min(len(schema), 20) / 20.0,
               min(len(table.get("foreign_keys", []) or []), 5) / 5.0,
               cosine(pooled, question_vector),
               1.0 if aggregate_cue else 0.0,
               0.0]
        table_priority = _score(pooled, lex)
        columns = []
        n_columns = max(len(table.get("columns", [])), 1)
        for position, (column_name, _cstart, cend) in enumerate(column_spans):
            cpooled = pool(start, cend)
            if cpooled is None:
                continue
            column = table["columns"][position]
            cparts = content_tokens(column_name)
            cnorm = norm_tokens(column_name)
            chit = sum(1 for part in cparts if part in question_tokens)
            cnorm_hit = sum(1 for part in cnorm if part in question_norm)
            cidf = sum(question_idf.get(part, 0.0) for part in cparts if part in question_tokens)
            cjoined = normalize(column_name)
            label_hit = 1.0 if singular(column_name) in label_set else 0.0
            label_overlap = 0.0
            for part in cnorm:
                if part in label_set:
                    label_overlap = max(label_overlap, 1.0 if label_hit else 0.5)
            numeric = 1.0 if is_numeric(column.get("type")) else 0.0
            clex = [chit / 3.0, cidf / 10.0,
                    1.0 if cjoined and cjoined in question_joined else 0.0,
                    chit / len(cparts) if cparts else 0.0,
                    1.0 if cjoined and cjoined in draft_text else 0.0,
                    1.0 if cjoined and hint_text and cjoined in hint_text else 0.0,
                    1.0 if column_name in draft_text else 0.0,
                    1.0 if hint_text and column_name in hint_text else 0.0,
                    table_scores.get(key, 0.0), 0.0,
                    math.log(1 + len(table["columns"])) / 3.0,
                    1.0 if table.get("foreign_keys") else 0.0,
                    0.0, 0.0, len(cparts) / 3.0,
                    label_hit, label_overlap,
                    cnorm_hit / max(len(cnorm), 1),
                    min(len(question), 200) / 200.0,
                    numeric,
                    aggregate_cue * numeric,
                    cosine(cpooled, question_vector),
                    position / n_columns,
                    math.log(1 + n_columns) / 3.0]
            columns.append({"priority": _score(cpooled, clex), "name": column_name})
        by_name = {str(column["name"]).lower(): column for column in table.get("columns", [])}
        ordered_columns = [by_name[item["name"]] for item in
                           sorted(columns, key=lambda item: -item["priority"]) if item["name"] in by_name]
        ordered.append({"name": table["name"], "columns": ordered_columns,
                        "foreign_keys": table.get("foreign_keys", []),
                        "priority": table_priority})
    ordered.sort(key=lambda table: -table["priority"])
    for table in ordered:
        table.pop("priority", None)
    return ordered
