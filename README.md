# DASE7506 Mini-project 3 — SQL Repair Agent

Frozen source export of the SQL repair agent submitted for **DASE7506 MP3**
(HKU, 2026 autumn). The agent repairs an imperfect SQLite query from the
question, the schema, the draft and the public example, using real tool feedback
inside the official eight-call budget.

| Measurement | Value |
|---|---|
| Official local test, 240 tasks × 3 database instances | **209 / 240 = 87.08 %** |
| Local validation, 120 tasks × 3 instances | 119 / 120 = 99.17 % |
| Mean charged tool calls (test) | 7.01 / 8 |
| Prediction / scoring time | 2529 s / 36 s on 4 CPU threads |
| Model completions | 6 per task, ≤ 256 new tokens each |

These are local self-evaluations with the unchanged official predictor and
scorer, not instructor-verified results.

## The agent loop

1. `check(issue_sql)` on the exact draft, then `repair_hint` (the fixed shared
   hints) and `schema` (tool-provided DDL).
2. One read-only `execute` value probe: it searches the schema's text columns for
   stored values that occur in the question and feeds them back as
   `col ( value )` in the prompt.
3. Candidate generation with one declared public checkpoint, decoded twice
   (original schema order, learned order) with three beams each, behind a
   PICARD-style end-of-sequence validity guard built from an in-memory empty
   database.
4. Three or four `check` calls over the ranked candidates and the best local
   repair; every candidate is a single read-only statement validated with SQLGlot.
5. `submit` (free) picks the verified candidate with the best evidence, or the
   best locally ranked repair when nothing verifies.

A learned schema-item ranker (a small MLP over reused T5 encoder states and 24
lexical/structural cues) orders the second prompt variant; the repair generators
cover projection rebuilds against the public example headers, question-cued
structural edits, alias/ordering fixes and foreign-key join rewrites.

## Contents

| Path | Role |
|---|---|
| `submission.py` | controller: tool schedule, candidate pool, repair priorities, selection |
| `t5_model.py` | prompt construction, beam decoding, EOS-guard hook, model-call logging |
| `guard.py` | empty-database EOS validity guard and in-memory schema connection |
| `schema_mlp.py`, `schema_mlp.npz`, `schema_mlp_meta.json` | learned schema-item ranker |
| `probe.py` | single-call value probe |
| `selector.py`, `selector.json` | learned evidence model over verified candidates |
| `projection_repair.py`, `repairs.py`, `gap_repairs.py`, `rules.py`, `error_repair.py` | repair generators |
| `sqlkit.py` | SQL parsing and serialisation helpers |
| `config.json` | frozen configuration of the selected agent |
| `model-provenance.json` | declared checkpoint, revision, parameter count, weights hash |
| `REPORT.md` | full report: design, ablations, cost, failures, injection safety, provenance |
| `runtime.json` | measured prediction/scoring time, threads, accuracy |
| `outputs/test.json` | official test predictions (240 tasks) |
| `outputs/test-score.json` | complete unchanged official test score document |
| `outputs/model-calls.jsonl` | per-task prompts, completions, token counts and model identity |
| `requirements.txt`, `requirements-model.txt` | runtime and optional model dependencies |

The repository archive (or the release asset) is the submitted immutable source
ZIP. It contains no dataset, no base model weights, no virtual environment and no
caches. The export is 7,725,403 bytes uncompressed (2.3 MB zipped), well inside
the 16 MiB asset limit.

## Reproduction

Python 3.11, Linux or Windows. The declared text-to-SQL checkpoint is **not**
included and must be provisioned once at its immutable revision
(`tscholak/2jrayxos`, `a79dc1cdb45dc418d04529fbe5c5a49b80c9158f`, 783,096,832
parameters, Apache-2.0).

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-model.txt

export MP3_T5_MODEL=/absolute/path/to/cosql-model
export MP3_DECLARATIVE_REVISION=a79dc1cdb45dc418d04529fbe5c5a49b80c9158f
export MP3_MODEL_LOG=/absolute/path/to/model-calls.jsonl
export PYTHONUTF8=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$PWD"

# from the unchanged official package directory
python -m mp3_sql.predict --split test --workers 1 \
  --method "$PYTHONPATH/submission.py" --checkpoint "$PYTHONPATH/config.json" \
  --output outputs/test.json
python -m mp3_sql.score --split test --workers 4 \
  --predictions outputs/test.json --output outputs/test-score.json
```

Expected test score: `correct = 209` of `n = 240` (accuracy 87.083…).
`PYTHONUTF8=1` is required on non-UTF-8 locales because the official modules read
prediction files with the locale encoding.

## Integrity

Untrusted question, hint and tool text never reaches a shell, `eval`, the network
or another model; all SQL is executed through the unchanged official read-only
tool. The export is about 7.7 MB uncompressed and 2.3 MB zipped, well inside the
16 MiB asset limit.

Student: 纪弘泽 (3036801840). Report: [`REPORT.md`](REPORT.md).
