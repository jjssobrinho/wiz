# Changelog

## 0.2.0

Processing flows on top of the 0.1 format library. The on-disk format is unchanged
(`wiz_version` stays `"0.1"`); [SPEC.md](SPEC.md) now also documents history
entries, attribute renames and how jobs maintain `sorted_by` and `wiz_id`.

### Flow runtime (`wiz.runtime`)
- Gathers (runs of traces sharing the primary sort key) stream through a chain of
  modules one at a time, as Python generators.
- `StreamInfo` describes each stream before any data moves (nt, dt, t0, attributes,
  sort keys, grouped). `Flow.validate()` checks the whole chain up front: parameters,
  attribute names, expressions, gather requirements, output paths.
- Modules declare typed parameters (`int float str bool keys expr selector path`),
  optional actions, and a JSON descriptor (`Module.describe()`) used for docs and
  completion. Registry: `@register_module`, `get_module`, `list_modules`.
- Instrumentation: progress on stderr at most every 2 s, and a per-step summary
  (gathers/traces in and out, seconds spent inside each module), also in a log file.
- Planner: `@planner_rule` rewrites the module list before validation; the first
  rule fuses `in` + `sort` so the input is read in sorted order without buffering.
- Failed runs call `abort()` on every module so partial outputs and temporary files
  are removed.

### Job files and commands
- Job language: `module [action] key=value ...`, quoted values, balanced
  parentheses, comments, line continuation, repeatable parameters, and `$VAR` /
  `${VAR}` environment expansion (undefined variables are errors).
- Errors point at `file:line:col` with the module name and did-you-mean
  suggestions; the CLI shows the line with a caret.
- `wiz run JOB [--dry-run]`: validate and run; the log is written next to the job.
- `wiz modules [NAME] [--markdown]`: list modules, print a descriptor, or generate
  the README module reference.
- `wiz attr add|delete|rename DATASET ...`: edit attributes in place (chunked,
  traces untouched, history entry).
- `wiz list DATASET keys=... [select=...]`: print header values from header columns
  only.
- `examples/marmousi_qc.job`, a water-bottom amplitude QC flow.

### Modules
- `in`: wiz datasets or SU files read directly; `list(...)`/`range(...)` selectors
  computed on headers before traces are read; gathers from `sorted_by`, else chunks.
- `out`: wiz or SU, `drop=`, `overwrite=`; keeps `wiz_id` and the sort order; writes
  atomically; records the job in the history; passes gathers on.
- `sort`: stable, descending keys with `-`; `scope=gather` (streaming), fused with
  `in`, or a barrier that spills to a temporary dataset.
- `attributes`: `add` (expression, constant, or a key/value table interpolated
  linearly), `delete`, `rename`.
- `list`: aligned per-trace or per-gather listings, to stdout or a file.
- `qcamp`: RMS amplitude in a per-trace time window (from t0 or delrt), NaN with a
  warning for empty windows, optional per-gather CSV summary.

### Library
- `wiz.expr.Expr`: safe expression evaluator (ast whitelist, float64, exposes the
  attribute names used).
- `wiz.select`: selector parsing and masks.
- `Dataset.add_attribute_chunks()` and `Dataset.rename_attribute()`.
- `wiz.su.SuFile` / `encode_su()` / `su_dt_us()`: the SU conversion shared by
  `su2wiz`, `wiz2su`, `in` and `out`. `su2wiz` checks headers in one pass over the
  file instead of one pass per field.

## 0.1.0

- wiz format v0.1: directory with `meta.json`, `traces.f32` and one column file per
  attribute; atomic writes; hidden `wiz_id`.
- `Dataset` / `DatasetWriter`; adding and deleting attributes without rewriting traces.
- SU conversion (`wiz su2wiz`, `wiz wiz2su`), byte-identical round trip in either
  byte order; `wiz info`.
