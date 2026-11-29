"""Candidate generator around the declared public T5 checkpoint (independent code).

Two prompt branches (original and question-ranked schema order), three beams
each, with a schema-only EOS validity guard. Everything is a candidate source:
parsed SQL is executed through the official tools like any other candidate.
"""
import os
import threading
import re
import json
import hashlib

import sqlglot
from sqlglot import exp

STATE = {"tokenizer": None, "model": None, "calls": 0,
         "connections": {}, "lock": threading.Lock(), "identity": None}

MAX_PROMPT_TOKENS = 1024
MAX_NEW_TOKENS = 256
MODEL_REPO = "tscholak/2jrayxos"
MODEL_REVISION = os.environ.get(
    "MP3_DECLARATIVE_REVISION", "a79dc1cdb45dc418d04529fbe5c5a49b80c9158f")


def _identity(directory):
    if STATE["identity"]:
        return STATE["identity"]
    path = os.path.join(directory, "model.safetensors")
    digest = None
    if os.path.exists(path):
        hasher = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                hasher.update(block)
        digest = hasher.hexdigest()
    STATE["identity"] = digest
    return digest


def _log(record):
    path = os.environ.get("MP3_MODEL_LOG")
    if not path:
        return
    try:
        with STATE["lock"], open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        pass


def load():
    if STATE["model"] is not None:
        return True
    directory = os.environ.get("MP3_T5_MODEL")
    if not directory or not os.path.isdir(directory):
        return False
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True,
                                              trust_remote_code=False)
    model = T5ForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32)
    model.eval()
    STATE["tokenizer"] = tokenizer
    STATE["model"] = model
    _identity(directory)
    return True


def schema_text(schema, values=None):
    """Linearise like the checkpoint's training data: lower-case names."""
    parts = []
    for table in schema or []:
        columns = []
        for column in table.get("columns", []):
            name = str(column["name"]).lower()
            observed = (values or {}).get((str(table["name"]).lower(), name))
            if observed:
                columns.append(f"{name} ( " + " , ".join(str(v) for v in observed) + " )")
            else:
                columns.append(name)
        parts.append(f'{str(table["name"]).lower()} : ' + " , ".join(columns))
    return " | ".join(parts)


def build_prompt(question, schema, values=None):
    return f"{question} | database | {schema_text(schema, values)}"


def strip_prefix(text):
    text = (text or "").strip()
    if "|" in text:
        prefix, _, rest = text.partition("|")
        if prefix.strip().lower() in ("database", ""):
            return rest.strip()
    return text


def parse_sql(text):
    text = strip_prefix(text)
    if not text or len(text.encode()) > 16000:
        return None
    try:
        tree = sqlglot.parse_one(text, read="sqlite")
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        return None
    if any(isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Create,
                             exp.Drop, exp.Command, exp.Into)) for node in tree.walk()):
        return None
    try:
        return tree.sql(dialect="sqlite")
    except Exception:  # noqa: BLE001
        return None


def generate(question, db_id, schema, draft=None, hints=None, values=None,
             example_columns=None, beams=3):
    """Return candidates best-first: list of dicts with sql/branch/rank/score."""
    if not load():
        return []
    import torch
    from transformers import LogitsProcessorList
    from guard import EOSGuard, connection
    from schema_mlp import order_schema
    tokenizer, model = STATE["tokenizer"], STATE["model"]
    con = connection(db_id, schema)
    ranked_schema = schema
    try:
        base_prompt = build_prompt(question, schema)
        ranked_schema = order_schema(model, tokenizer, base_prompt, question,
                                     draft or "", hints or [], schema,
                                     example_columns or [])
    except Exception:  # noqa: BLE001
        ranked_schema = schema
    results = []
    branches = [("ranked", ranked_schema), ("original", schema)]
    for branch_name, ordered in branches:
        prompt = build_prompt(question, ordered, values)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=MAX_PROMPT_TOKENS)
        guard = EOSGuard(tokenizer, con, "database")
        with torch.inference_mode():
            output = model.generate(
                **inputs, num_beams=beams, num_return_sequences=beams,
                max_new_tokens=MAX_NEW_TOKENS, early_stopping=True,
                logits_processor=LogitsProcessorList([guard]),
                output_scores=True, return_dict_in_generate=True)
        sequences = output.sequences
        scores = getattr(output, "sequences_scores", None)
        if scores is None:
            scores = [0.0] * len(sequences)
        input_tokens = int(inputs["input_ids"].shape[1])
        seen = set()
        for index, sequence in enumerate(sequences):
            decoded = tokenizer.decode(sequence, skip_special_tokens=True)
            sql = parse_sql(decoded)
            _log({"task_id": db_id, "prompt": prompt,
                  "branch": branch_name, "within_branch_rank": index,
                  "generated_text": decoded, "sql": sql,
                  "score": float(scores[index]),
                  "input_tokens": input_tokens,
                  "output_tokens": int(sequence.shape[0]),
                  "num_beams": beams, "num_return_sequences": beams,
                  "max_new_tokens": MAX_NEW_TOKENS,
                  "model": MODEL_REPO, "revision": MODEL_REVISION,
                  "weight_sha256": STATE["identity"],
                  "actual_parameters": 783096832,
                  "device": "cpu", "model_dtype": "torch.float32"})
            if not sql:
                continue
            key = " ".join(sql.split()).lower()
            if key in seen:
                continue
            seen.add(key)
            results.append({"sql": sql, "branch": branch_name, "rank": index,
                            "score": float(scores[index])})
        STATE["calls"] += 1
    return results

