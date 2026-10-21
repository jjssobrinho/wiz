# Changelog

Package versions (this file) and the on-disk format version (`wiz_version` in
`meta.json`) are numbered independently; see *Versioning* in [SPEC.md](SPEC.md).

## Unreleased

### Live progress table
- On a terminal, `wiz run` shows the per-step table of the summary (gathers and
  traces in/out, seconds) while the flow runs, redrawn in place about every
  second and below each log message, with the elapsed time and reading rate. On a
  terminal too short for every step it shows the first steps that fit and how
  many are hidden. Off a terminal (pipes, redirected stderr) the plain progress
  lines are written as before; `<job>.log` keeps them in either case.

### Performance
- `rankreduce`: the windows of a gather are processed as batches (one FFT and one
  batched SVD per window shape, `wiz.fxrank.fx_windows`) instead of one at a
  time. Output is unchanged (bit-identical on the Marmousi test data). Small
  windows gain most: `twin=100 xwin=20` on 27360 traces takes 10.6 s instead of
  23.4 s with 1 worker, and `workers=` now scales (4.5 s with 4; before, more
  workers made it slower, up to 82 s with 10, as the threads contended for the
  GIL).

### Dataset expiry
- `out expire_days=N` tags a wiz dataset to expire N days after the run (an
  `expires` key in its `wiz run` history entry; SPEC, *Expiry*); `wiz info` shows it.
  `wiz expire DATASET --days N | --never` changes or removes the tag. `wiz clean
  DIR...` lists the expired datasets below each directory with their size;
  `--delete` removes them (symbolic links are not followed). Nothing is deleted
  until `wiz clean --delete` runs (e.g. from cron). The format version is unchanged.

### Modules
- `rankreduce`: random-noise attenuation by f-x rank reduction per gather.
  `method=mssa` truncates the SVD of each frequency slice's Hankel matrix to
  `rank` (Oropeza & Sacchi 2011, one spatial axis); `method=drr` also damps the
  kept singular values with `damping=` K (Huang et al. 2016). Band `fmin`/`fmax`
  (others pass unchanged), windows `twin`/`tover` (ms) by `xwin`/`xover`
  (traces) merged with `taper=` weights that add up to one; `out=` (default:
  overwrite `vector`), `noise=` (the removed part), `workers=` (threads; same
  output). Gathers with fewer than 2*rank+1 traces pass unchanged, dead traces
  stay zero. Kernel in `wiz.fxrank` (numpy only). References: Oropeza, V., and
  M. Sacchi, 2011, Simultaneous seismic data denoising and reconstruction via
  multichannel singular spectrum analysis: Geophysics, 76(3), V25-V32; Huang,
  W., R. Wang, Y. Chen, H. Li, and S. Gan, 2016, Damped multichannel singular
  spectrum analysis for 3D random noise attenuation: Geophysics, 81(4),
  V261-V270. Defaults `method=drr rank=3 damping=4 twin=500 tover=100 xwin=30
  xover=10`, checked on one controlled synthetic only
  (`tools/tune_rankreduce.py`; README, *Random noise*); each parameter's help
  says how to adjust it. Example: `examples/rankreduce_qc.job` (`noise=` and
  `qcamp` on TRACE and NOISE).
- `stack`: one trace per gather with SU sustack's samples (`normpow`, checked
  against sustack) on every vector, keeping every attribute: constant ones exactly,
  varying ones reduced (`mean` for floats, `first` for integers, or
  `reduce=name:rule`: mean, median, min, max, first, last, sum). `nhs` = fold
  (adding up stacked `nhs`), `tracl` renumbered, `offset` 0 unless reduced, fresh
  `wiz_id`s; the log lists the attributes that varied.
- `autocorr length=L`: the autocorrelation of each trace (FFT, zero-padded so no
  lag wraps), lags -L/2 .. +L/2, appended after the last sample: 3500 ms of data
  and `length=1000` give 4500 ms with lag 0 at 4000 ms (attribute `ac_lag0`).
  `vectors=` (default TRACE; the others get zeros), an optional `from=`/`to=`
  window (expressions), `scale=peak|one|none`. `timegate` removes it again.
- `timegate time=T`: extend the traces with zeros, or cut them, to end at `T` ms
  (`t0` unchanged). `shift time=S`: move the samples `S` ms along the time axis
  (zeros fill in, nothing wraps), `S` a number or a per-trace expression in whole
  samples; `vectors=` (default all) and `attributes=` (time attributes moved
  along). Both warn when non-zero samples are lost. Together they make room around
  the data and take it away exactly.
- `stats` and `wiz stats`: Madagascar's `sfattr` statistics (rms, mean, norm
  with `lval=`, var, std, max/min, nonzero, samples, short) for a vector, over
  the stream (`per=all`, the default), per gather (report lines and a `summary=`
  CSV) or per trace (attributes `out=PREFIX_stat`), optionally in a `from=`/`to=`
  window. Same values as sfattr (checked against it); positions as wiz_id,
  gather key, offset and time; stable variance; NaN/inf left out and counted.
- `radon_demult`: Radon demultiple per gather with Madagascar's `sfradon`
  (forward, mask at `cut=` with a centered cosine taper, inverse to the gather's
  offsets). Parabolic (`x0`, `qmin`/`qmax`/`nq` in ms) or linear (`pmin`/`pmax`/`np`
  in s/km); `keep=multiples|primaries` with complementary weights;
  `inversion=hires|ls|adjoint`, `eps` and the sharpening options. Offsets go
  through an offset file, so irregular gathers work. Logs each gather's model
  energy on both sides of the cut. Checked against sfradon run by hand.
- `mute` (after SU's `sumute`): mute above, below, inside or outside a time
  given by an attribute expression (`time=wb_twt-100`) or an x/t table;
  tapers `cosine` (sumute's sin²), `linear`, `sine`, `blackman`, placed in the
  data, in the muted zone or centered; `vectors=` (no default) names the vectors
  to mute; `mask=` outputs the weights; writes `muts`/`mute`. Checked against sumute modes 0-4 (README,
  *Muting*).
- `out`: `overwrite` now defaults to `true`; set `overwrite=false` to refuse
  replacing an existing output.

### External programs
- `sustolt` adapter (SU Stolt migration, stream mode, 1:1): `tmig` in ms, `vmig`
  in m/s, `dxcdp` in m; checked against a direct sustolt run. Traces whose cdp is
  outside `cdpmin`..`cdpmax` are dropped by the program, which the 1:1 check
  reports, so select that range first.
- Transforms take `tpad=` (ms, forward, default 0): zero time on top of each
  trace before the program, kept in the transformed stream (it starts `tpad`
  earlier, `t0` negative), so model energy at negative tau is not cut off. With
  `sfradon` linear on shots, the direct wave and far-offset reflections reach
  negative tau; without the pad that energy is lost and the inverse shows a fan
  of lines from zero offset and time. The inverse finds the pad from the time
  axes (the forward's input, or `geometry=`) and removes it. Transforms may now
  change `nt` as their validation declares.
- `sfradon` linear transform: the `p` attribute is now true slowness in s/km for
  any `x0` (`1000 * p / x0`; it was `1000 * p`, right only for `x0=1`). Transform
  axes take `divide_by:`; descriptors list in `match:` the parameters an inverse
  must repeat from its forward (`sfradon`: `parab`, `x0`), and a mismatch in the
  same flow is an error.
- Transform inverse: `geometry=` may name a dataset that an `out` earlier in the
  same flow writes (it exists only when the flow ends). Validation, and so the
  editor, uses what that `out` writes; the run restores the traces from the
  forward's stash. Without a forward before it, the inverse asks for a later job.
- `transform` trace behavior: one gather in, one out with the same key and `nt`,
  any number of traces (checked by the flow). `sfradon` is a curated transform
  descriptor: `adj=y` to p (s/km) or q (ms, `parab=y`) keeping the gather key and
  `keep=` attributes, with fresh `wiz_id`s (`Flow.new_ids`, unique within the job);
  `adj=n` restores the original traces exactly, from the forward's stash
  (`Gather.attachments`, carried by the flow) or `geometry=`. `StreamInfo.domains`
  makes validation, the editor and `--dry-run` show the p/q stream and its
  inverse. Descriptors gain a `transform:` section. Booleans accept `y`/`n`.
- `workers=N` for `radon_demult` and every gather-mode adapter (SU gather mode,
  Madagascar): N gathers through their programs at once, results and log in
  input order and identical to one worker; programs killed if the flow fails.
  On 10 Marmousi CMPs, `radon_demult` 25.6 s -> 4.8 s and `suradon` 3.2 s -> 0.7 s
  with `workers=10`. Shared helper `wiz.runtime.parallel.OrderedWorkers`.
- `suradon` adapter (SU, gather mode, 1:1): `choose=1/2/3`; 0 and 4 change the
  traces and are refused, pointing to `radon_demult`. Checked against the program
  run directly.
- Descriptors: `refused: {value: message}` on a parameter (checked before
  `choices`), and `ensemble: {key:, size:}` for SU programs that group traces
  themselves: the key follows the gather key, the size each gather's trace count.

### Language server
- `wiz lsp --check`: whether the server can start (pygls installed) and the
  command editors should use (the full path when `wiz` on PATH is missing or
  another install). Without pygls, the error gives the exact install command
  for the Python that runs wiz (it no longer suggests `pip install 'wiz[lsp]'`;
  wiz is not on PyPI). README *Install*: step-by-step setup on a new computer,
  editors included.
- Module completion fills the snippet from the first example whenever it has
  every required parameter, so modules whose parameters depend on each other
  (`radon_demult type=parabolic x0= qmin= ...`, `attributes add name= expr=`)
  complete to a usable line. Help text from docstrings has its whitespace collapsed.
- Help for writing jobs: every module declares `examples` and per-action
  `action_help` (descriptor fields; README reference, `wiz modules NAME`). Hover
  shows the action's help, the parameters as a plain list (readable in Neovim)
  and the examples; module completion fills the snippet's tab stops with the
  first example's values. A missing parameter quotes that example.
- "Did you mean" with a quick fix (`textDocument/codeAction`):
  `traces compute PRIM=TRACE-MODEL` -> `name=PRIM expr=TRACE-MODEL` (also
  `attributes add`), and a bare word where an action's one required parameter
  belongs, e.g. `traces delete MODEL` -> `names=MODEL`, `sort fldr` -> `keys=fldr`.
- Semantic highlighting: `wiz lsp` answers `textDocument/semanticTokens/full` and
  `/range`. Token types `module`, `action`, `parameter`, `vector`, `attribute`,
  `function`, `macro`; modifiers `declaration`, `modification`, `defaultLibrary`,
  `dropped` (README, *Editor support*). Names are classified from static
  validation (the stream each module sees), so a vector or attribute name is
  colored exactly when completion would offer it, including inside quoted
  expressions. Dropped vectors and later references to them carry `dropped`.
- Diagnostics and semantic tokens share one cached analysis per document text.
- A vector named in a `vector`/`vectors` parameter carries `modification` when
  the module rewrites it in place (`mute vectors=`). Neovim shows `modification`
  in italic, VS Code too (`*.modification:wizjob`).
- Completion inside `merge=`: a `vec(path, SOURCE, NEW)` snippet, file and folder
  names for the path, and the vectors of that dataset for `SOURCE`.
- `Flow.validate()` keeps `flow.infos` for the steps validated before an error.

### Editors
- Neovim plugin in `editors/nvim` (Neovim >= 0.11): filetype, syntax fallback,
  the language server via `vim.lsp.config`, completion autotrigger,
  `:WizRun` / `:WizDryRun`, default highlight links for the semantic tokens
  (`opts.semantic_tokens`), and a headless smoke test.
- Neovim: vectors and `$VARS` stand out in the default colorscheme, which gives
  `Type` and `PreProc` the color of plain text: the plugin then links them to
  `DiagnosticWarn` (yellow) and `Removed` (pink) instead.
- Neovim: deleting text (a typo that closed the menu) asks for completion again
  when the cursor is left after a name or a trigger character.
- VS Code: declares the custom token types and the `dropped` modifier, maps
  them to TextMate scopes, enables semantic highlighting for `wizjob` and
  strikes dropped vectors through. The TextMate grammar remains the fallback.

## 0.4.0

External programs (SU, Madagascar) as flow modules, and a language server for job
files. Writes **format 0.2**; reads 0.1 and 0.2.

### Breaking
- Job files: an indented line always continues the module above it; a module starts
  at column 1. A job that indents module lines must start them at column 1 (the
  error says so).

### External-program adapters
- `wiz.adapters`: run SU and Madagascar programs as flow modules, each described by
  a YAML file (docs/ADAPTERS.md, docs/adapter.schema.json), read from
  `$WIZ_ADAPTER_PATH`. A module is registered only when its program is found on
  PATH, or in `$CWPROOT/bin` / `$RSFROOT/bin`. `wiz modules --all` lists the others
  with the reason.
- SU programs run in stream mode (one process, concurrent writer and reader
  threads) or gather mode. wiz_id travels in unass0/unass1 and is checked on
  return. Only declared headers are read back. Parameters in seconds are given in
  ms. Every adapter takes `vector=` and `out=`.
- Madagascar programs run per gather on RSF streams through pipes.
- Run summary: process count and time inside external programs per adapter step.
  The run log also gets debug messages (command lines, program stderr), which the
  terminal does not show.
- New dependency: PyYAML.
- Built-in SU adapters (`src/wiz/adapters/su/`): sugain, sufilter, sumute, sunmo
  (stream, 1:1), sufxdecon, sudipfilt (gather, 1:1), sushw (stream, 1:1, writes
  its `key=` headers) and sustack (reducing). Each was checked against `sudoc` and
  the SU source, and is tested to match the program run directly.
- `wiz adapter draft-su PROGRAM`: drafts a descriptor from an SU self-doc, marked
  `review: true` (never registered until the flag is removed).
- Descriptors: `table:` parameters (one row per job line, written row by row, e.g.
  sunmo's tnmo/vnmo per cdp), `strs` su_key parameters as `$param` headers,
  units `m/s`. `$WIZ_ADAPTER_PATH` is searched before the built-in descriptors, so
  it can override them.
- `Param(choices=...)` on list types checks each item.
- Built-in Madagascar adapters (`src/wiz/adapters/rsf/`, gather mode, 1:1):
  sfbandpass, sffxdecon, sfagc (axis 2: trace) and sfmutter (axis 2: offset,
  run with `half=n`). Each was checked against rsf.doc and the source, and is
  tested to match the program run directly on .rsf files.
- `wiz adapter draft-rsf PROGRAM`: drafts a descriptor from Madagascar's Python
  self-doc (rsf.doc), with units guessed for review (`review: true`).
- Descriptors: `fixed_args` (always passed, not exposed as parameters).
- `examples/demultiple.job`: SRME demultiple and stack with srme (adapt_l2_local),
  Madagascar (sfbandpass) and SU (sugain, sunmo, sustack) in one flow, with NMO
  velocities from the Marmousi-II model. Its test runs when WIZ_TEST_SU and
  SRME_TEST_PRED are set: it checks the trace counts in the log and the stack's
  vectors, and opens the stack in SeisVis when SEISVIS_PYTHON (or
  ~/projects/seismic_view/.venv) is found.
- README: an *External programs* section (how adapters work, ms units,
  `vector=`/`out=`, adding a program by draft and review).

### Datasets
- The `wiz run` history entry written by `out` records `log`: the absolute path of
  the run log that created the dataset (`<job>.log`), or `null` when the flow ran
  without one. An extra history key: the format stays 0.2.

### `wiz lsp`
- A language server for job files (language id `wizjob`, `*.job`) over stdio,
  with pygls as the optional extra `wiz[lsp]`. Diagnostics (debounced, static,
  every syntax/parameter error, warnings), context-aware completion (modules with
  snippets, parameters, choices, vectors and attributes of the stream at the line,
  selectors, expression functions, paths, `$` variables) and hover (modules,
  parameters, where an attribute or vector came from). See README, *Editor support*.
- `StreamInfo.origins`: where each attribute and vector entered the stream (an
  input file, or a module at a job line).
- `Module.warn()`: located validation warnings, collected in `Flow.warnings` and
  printed by `wiz run --dry-run`. `out` warns at validation about what an SU output
  leaves out.
- `Flow.validate(static=True, header_checks=True)` also warns when `select=`
  matches no traces (reads only those header columns of wiz datasets, cached).
- `Param(refers="attribute" | "vector")` marks str parameters naming an existing
  attribute or vector (descriptor key `refers`).

### Language-server support

- `wiz modules --json` prints every registered module's descriptor (built-in and
  plugin), validated against `docs/descriptor.schema.json`. Parameter descriptors
  gain `units` (new `Param(units=...)`) and `functions` (for `selector`
  parameters: `list`/`range` and their arguments). Module descriptors gain
  `action_params`, the parameters of each action.
- Every `JobError` from parsing or validation carries `.span` (`wiz.runtime.Span`:
  line, col, exclusive end_col) of the token at fault, also through `$VAR`
  expansion. Messages are unchanged. Parsed values (`RawValue`) and steps carry
  spans of their keys, values, module names and actions.
- `Flow.validate(static=True)` skips everything that reads samples or compares
  header values (merge match checks); an SU input is described from its first
  header (every SU field is listed). Modules see `self.static`.
  `Flow.validate(until_line=N)` / `Flow.stream_at(N)` stop at the module at line N
  and give the stream entering it.
- `wiz.env` next to a job supplies `KEY=VALUE` variables for `$VAR` expansion
  (literal values; the process environment wins). Used by `load_job()` and so by
  `wiz run`.


### Plugins
- Other packages contribute modules through entry points in the `wiz.modules`
  group: a Python module whose import registers modules, a callable, or a Module
  class. `wiz run`, `wiz modules` and `build_flow()` load them after the built-in
  modules (`wiz.runtime.load_modules()`). A plugin that fails to load is skipped
  with a warning naming it and the error, and its partial registrations are undone.
- Each module records its source package: a `wiz modules` column (`builtin` for
  core modules) and `"source"` in `describe()`.

### Parameter types
- `ints`, `floats`, `strs`: comma-separated lists (`gain_clip=0.5,2`).
- `allow_none=True`: `none` in a job file (or `None` from Python) means no value,
  overriding the default; `job_line()` writes it back.
- `vectors` parameters declared `suffix=True` accept `NAME:suffix` items (e.g.
  `MODEL:hilbert`): the name is checked against the stream, and the item converts to
  a `VectorRef` (a `str` with `.name` and `.suffix`). Other vector parameters refuse
  suffixes.
- Descriptors gain `allow_none` and `suffix`.

### CLI and `list`
- `wiz ... | head` no longer prints a BrokenPipeError traceback: the CLI exits
  quietly with status 141 (also for `wiz run` when a module writes to stdout).
- `list gathers=true` no longer prints min/max columns for the gather key itself.
- `list` prints floating-point values with 5 significant digits (`0.0023439`,
  `1.0673`); `digits=` changes it. Integers print in full; columns stay aligned.

### Job files
- A module no longer has to fit on one line: it starts on a line at column 1 and
  every following indented line continues it (see *Breaking*).
- Table parameters (`Param(..., table="name")`) for values that vary, e.g. with
  time: each line of the module's block is one row; every column converts to a
  list with one value per row. Rows are checked for missing required columns and
  repeated keys, with file:line:col errors. Descriptors gain a `"table"` field.
- `Module.job_line()` writes repeatable parameters once per value (previously
  joined into one value, which did not parse back for `in merge=`) and table rows
  on indented lines; `--dry-run` prints those rows under the module.

## 0.3.0

Named trace vectors, on disk and in flows. Writes **format 0.2**; reads 0.1 and 0.2.

### Format 0.2: named vectors
- A dataset holds one or more vectors: named sample arrays sharing `ntr`, `nt`,
  `dt` and the attribute columns, stored as `vectors/<NAME>.f32` (replacing
  `traces.f32`) and listed in `meta.json` under `"vectors"`. The default vector is
  `TRACE`.
- Naming rules, enforced everywhere names are created: vectors `^[A-Z][A-Z0-9_]*$`,
  attributes need at least one lower-case letter.
- Readers accept format 0.1 (read-only, `traces.f32` exposed as `TRACE`) and 0.2,
  and refuse other versions (previously any 0.x was accepted).
- `wiz upgrade` migrates a 0.1 dataset in place, atomically (hard link + meta.json
  switch); safe to re-run after an interruption.

### API
- `Dataset.vectors()`, `vector(name)`, `has_vector()`, `vector_stats()`,
  `add_vector()`, `delete_vector()`, `rename_vector()`; `Dataset.traces` is an alias
  for `vector("TRACE")`.
- **Breaking:** `Dataset.read(index, names, vectors=None)` returns
  `({vector: samples}, headers)` instead of `(samples, headers)`.
- `DatasetWriter.define_vector()`; `append()` takes `{name: samples}` or, as before,
  a single array for `TRACE`.
- `su2wiz(..., vector=)`, `wiz2su(..., vector=)` (warns about vectors not exported);
  `wiz su2wiz/wiz2su --vector`.
- `wiz info` lists vectors before attributes; `--vector-stats` adds min/max/rms
  per vector, computed in chunks.

### Vectors in flows
- **Breaking:** `Gather.data` is replaced by `Gather.vectors` (`{name: (ntr, nt)}`; a
  bare array still means `TRACE`); `StreamInfo.vectors` describes them and
  `StreamInfo.removed` remembers which module removed a vector.
- Universal `drop=` parameter: every module can remove vectors after it; implemented
  once in the runtime (validation and run time). A later use of a dropped vector
  fails validation naming the module that dropped it; dropping the last vector is an
  error.
- Parameter types `vector` and `vectors` (checked against the incoming stream);
  `common` flag in descriptors.
- Expressions: UPPER-case names are vectors (ntr, nt), lower-case names attributes
  (broadcast per trace); `Expr.vectors`, `Expr.attributes`, `Expr.divides`,
  `Expr.evaluate_counted()`. **Behaviour change:** division (and `%`) by zero gives 0
  instead of inf/nan, and is counted (a `where()` guard is not counted).
- `in`: reads all vectors (`vectors=` to choose); `merge=vec(path, SOURCE, NEW)`
  (repeatable, wiz or SU) adds vectors of other datasets with the same traces,
  matched on `match=` keys (default `fldr,tracf`) at validation, before any trace is
  read; works with `select=` and the fused sort.
- New `traces` module: `compute`, `copy`, `rename`, `delete` vectors; logs
  zero-denominator samples.
- `out`: `vectors=` (default all); SU output exports one `vector=` (default
  `TRACE`) and warns about the others. **Breaking:** the attribute filter `drop=` is
  now `drop_attributes=` (`drop=` is the universal vector parameter).
- `qcamp vector=` (default `TRACE`); `sort` spills and restores every vector.
- `Module.behavior()`: trace behavior can depend on parameters (`sort` is `1:1` with
  `scope=gather`, `barrier` otherwise, `fused` when fused with `in`); shown in
  `--dry-run` and in a new `behavior` column of the run summary.
- `wiz modules --markdown` documents common parameters once.
- `Module.behavior_is_param_dependent()` and the descriptor field
  `behavior_param_dependent`; `wiz modules` shows e.g. `barrier (param-dependent)`.
  The planner and the run summary use the configured `behavior()`, and validation
  rejects unknown values.

## 0.2.0

Processing flows on top of the 0.1 format library. The on-disk format is unchanged
(`wiz_version` stays `"0.1"`; format 0.2 came with 0.3.0); [SPEC.md](SPEC.md) now also documents history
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
