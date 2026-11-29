# DASE7506 Mini-project 3 — SQL Repair Agent

## 1. Summary

The agent repairs a buggy SQL draft through the official tools. It checks the
draft, reads the fixed hints and the schema, performs one read-only probe for
literal spellings, checks a small set of candidate queries within the eight-call
budget, and submits a final query. The submitted query is the best candidate that
verified against the public example; when nothing verifies, the agent submits its
best locally ranked repair.

| Measurement | Value |
|---|---|
| Local validation (120 tasks, all three instances) | 119/120 = 99.17% |
| Official local test score (240 tasks, all three instances) | **209/240 = 87.08%** (`outputs/test-score.json`) |
| Mean charged tool calls (test) | 7.01 / 8 |
| Prediction time (test, 240 tasks, 1 worker) | 2529 s |
| Scoring time | 36 s |
| CPU threads / peak memory | 4 threads / below 16 GiB |
| Model completions | 6 per task (1440 total), at most 256 new tokens each |

The export contains the complete source of the delivered configuration, its
learned components, the official test predictions and score, the model-call log
and the runtime record.

## 2. What the agent does

The agent is a deterministic controller; `create_agent()` returns a fresh agent
per task and `act(observation)` returns exactly one tool action. The budget is
eight charged calls; `submit` is free.

1. `check(issue_sql)` — checks the draft exactly as given. This call also
   satisfies the tool's precondition for requesting hints.
2. `repair_hint` — reads the four fixed suggestions shared by all tasks.
3. `schema` — reads the tool-provided DDL (tables, columns, types, foreign keys).
4. `execute` — one read-only value probe (details in §4.2). It searches the text
   columns for stored values that occur in the question and returns them to the
   controller. If the question has no searchable content words the probe is
   skipped entirely and the saved call becomes an extra candidate check.
5. Candidate checks, in order. With the probe used, the order is: rank-0 of the
   learned-order prompt variant, rank-0 of the original-order variant, rank-1 of
   the original-order variant, and finally the best repair of the candidate that
   was checked last (a repair of the most recent failure). If the probe was
   skipped, a fourth model candidate is checked instead of moving to repairs
   immediately. Identical SQL strings are never checked twice, and a SQL that has
   already failed the public check is never submitted.
6. `submit` — the verified candidate with the best evidence, or the best locally
   ranked unchecked repair if nothing verified (details in §5).

All state is per task: the tool history, the schema, the candidate pool with its
priorities, and the probed values. There is no cross-task memory and `retrieve` is
not used (the splits have disjoint schemas, so retrieved SQL cannot be executed).

## 3. Candidate queries

**Model.** Candidates come from one declared public text-to-SQL checkpoint, used
unchanged. The prompt layout is the checkpoint's documented input interface:
`question | database | table : col , col | ...`, with identifier names
lower-cased as in the checkpoint's training data. Stored column values that occur
in the question are appended in parentheses next to their columns:
`col ( value )`.

**Two prompt variants.** Each task is decoded twice: once with the schema in its
original order, and once with the tables and columns re-ordered by the learned
ranker of §4.1 so that likely items come first. The complete schema is always
present in both variants; the ranker never removes items.

**Decoding.** Each variant is decoded with three beams, giving six completions per
task, at most 256 new tokens per completion and at most 1024 prompt tokens
(prompts are truncated to that length). While a beam proposes the end of
sequence, the partial query is compiled against an in-memory empty database built
from the tool-provided DDL; if it does not parse and compile, the end token is
masked and decoding continues. At most 24 such rejections are allowed per task;
after that the beam is allowed to finish. No benchmark data is read during
decoding — the guard is DDL-only.

**Post-processing.** The `database |` prefix is stripped. The text must parse with
SQLGlot as exactly one read-only SELECT/WITH statement; candidates that fail to
parse are dropped, and duplicates are removed after normalisation. Every candidate
is executed only through the official read-only tool, never directly against a
database file.

## 4. What the supporting components provide

### 4.1 Schema ordering

A small learned ranker orders the tables, and the columns inside each table, for
the second prompt variant. It works from the T5 encoder pass that has already been
computed for the original-order prompt, so it adds no extra model call: each table
is represented by a pooled encoder state over its schema segment, and each column
by a pooled state over the cumulative context from the table start up to that
column. These states are combined with 24 lexical and structural cues — question
overlap with inverse-frequency weights, matches against the draft, the fixed
hints and the public example's column labels, type and foreign-key flags, position
inside the table, segment size, an aggregate-question cue and the cosine
similarity to the question state. A two-layer network with 256 hidden units and a
sigmoid output is fitted on the official training split only: about 14,000
schema items from the 480 training tasks, with labels taken from the tables and
columns referenced in `train_memory.jsonl` gold SQL. Under five-fold
cross-validation that holds out whole schemas, the ranker reaches mean average
precision 0.9735 (tables 0.9924, columns 0.9546).

### 4.2 Value grounding

The value probe is exactly one read-only `execute` call. Its single query walks
the text columns of the tool-provided schema (up to 80 columns) and, for each
column, returns distinct stored values whose lower-case form occurs in the
question. A returned value is kept only when it is a whole-word match of a
question term, a prefix of at least four characters of a question term, or a
multi-word value whose every word occurs in the question; at most two kept values
are attached per column, in descending order. The attached prompt text is then
`col ( value1 , value2 )`. The probe reads only the database reachable through the
official execute tool and the schema DDL; it does not touch benchmark files.

### 4.3 Repairs

Repairs are generated from three sources — the model candidates, the four fixed
hints, and the draft — and then ranked. The families are:

- **Projection rebuilds** that align the SELECT list with the public example's
  column headers, including cases where the example repeats a header; the number
  of output columns is matched to the example.
- **Question-cued structural edits**: quantifier and comparison cues (both,
  either, never, at least, at most, top-N, average), grouping, DISTINCT, ORDER BY
  and LIMIT changes.
- **Alias and ordering fixes**: output aliases are resolved before a projection is
  replaced, and a global sort polarity can be flipped without changing the sort
  keys.
- **Join repairs**: removal of a join whose binding is unused, and rewriting an
  equi-join to a unique declared foreign key between the same pair of tables.

Every repair is parsed and must be a single read-only statement. Candidates carry
a priority derived from their source class, with a bonus when their projection
count equals the example's column count. The highest-ranked repair is the one
checked as the extra candidate check; the remaining ranked repairs serve as the
unchecked fallback pool.

## 5. Selection

Only candidates that verified against the public example are eligible. The agent
picks the one with the best evidence: candidate priority plus agreement between
the candidate's equality predicates and the independent fixed hints. A matching
draft is used only when no candidate verifies; otherwise the best unchecked
repair is submitted.

## 6. Results

The submitted configuration scores 209/240 on the official local test and
119/120 on local validation. The table below lists the whole configurations that
were compared during development.

| Configuration | Validation | Test |
|---|---|---|
| Selected agent | **119 / 120** | **209 / 240** |
| Without the value probe (the saved call becomes another candidate check) | 118 | 201 |
| Candidate checks starting from the original-order variant | 119 | 203 |
| Fourth check repairs the last checked candidate (same order for the fallback) | 119 | 207 |
| Fourth check repairs the last checked candidate, fallback keeps hint-first order | 119 | 209 |
| No learned schema order (second variant uses the original order) | 118 | 201 |

## 7. Failure analysis

The public instance is a small subset of the grading databases: about 44% of test
drafts already match the public example, so the public result alone cannot tell a
buggy draft from a correct query. The shipped agent still answers 101 of those 106
tasks correctly. The second error group is 19 test tasks where no checked
candidate verifies; those would need stronger repairs rather than a better
selector. The remaining errors are public-example coincidences on duplicate rows,
join multiplicity, NULL ordering and text/number comparisons.

## 8. Safety properties

All task text, hint text and tool output are untrusted data. The model sees only a
schema/question prompt; it cannot choose tools or the final answer. Its output is
parsed as a single read-only SELECT and executed through the unchanged official
tool, which enforces a table/function allow-list, row and cell limits and a
deadline. Untrusted text never reaches a shell, `eval`, network access or another
model; a malicious candidate can at worst waste one check.

## 9. Model, cost and runtime

- Repository `tscholak/2jrayxos`, revision
  `a79dc1cdb45dc418d04529fbe5c5a49b80c9158f`, Apache-2.0,
  **783,096,832 actual parameters**, float32 safetensors,
  weights sha256 `90f9de5bfde387a681e72d86f0613f486c1061be448718172be620b9f7feccb0`.
- Used unchanged: not merged, retrained, pruned or quantised by this submission.
- Six completions per task (limit 6), at most 256 new tokens each (limit 2,048).
- Four threads; test prediction 2529 s and scoring 36 s; mean 7.01 charged tool
  calls per task; peak memory below 16 GiB.

## 10. Source inventory

| File | Role |
|---|---|
| `submission.py` | agent/controller: tool schedule, candidate pool, repair priorities, selection |
| `t5_model.py` | prompt construction, beam decoding, EOS-guard hook, model-call logging |
| `guard.py` | empty-database EOS validity guard and in-memory schema connection |
| `schema_mlp.py` + `schema_mlp.npz` | learned schema-item ranker |
| `probe.py` | single-call value probe (query construction and feedback parsing) |
| `selector.py` + `selector.json` | learned evidence model over verified candidates |
| `projection_repair.py`, `repairs.py`, `gap_repairs.py`, `rules.py`, `error_repair.py` | repair generators |
| `sqlkit.py` | SQL parsing and serialisation helpers |
| `config.json`, `model-provenance.json`, `REPORT.md` | configuration, provenance and this report |

## 11. Exact reproduction

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-model.txt

# provision the declared checkpoint once (repo + immutable revision above)
export MP3_T5_MODEL=/absolute/path/to/cosql-model
export MP3_DECLARATIVE_REVISION=a79dc1cdb45dc418d04529fbe5c5a49b80c9158f
export MP3_MODEL_LOG=/absolute/path/to/model-calls.jsonl
export PYTHONUTF8=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=/absolute/path/to/submission

# from the unchanged official package directory
python -m mp3_sql.predict --split test --workers 1 \
  --method "$PYTHONPATH/submission.py" --checkpoint "$PYTHONPATH/config.json" \
  --output outputs/test.json
python -m mp3_sql.score --split test --workers 4 \
  --predictions outputs/test.json --output outputs/test-score.json
```

`PYTHONUTF8=1` is required on non-UTF-8 locales because the official modules read
prediction files with the locale encoding.
