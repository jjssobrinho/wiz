# wiz — architecture overview

wiz (package 0.4.0, on-disk format 0.2) is a Python (>= 3.10) seismic processing
framework built around its own trace format. Dependencies: numpy, pyyaml; optional
pygls (language server). Entry point: the `wiz` CLI (`wiz.cli:main`).

It has four layers:

1. **Storage**: the wiz dataset format plus SU (Seismic Unix) conversion.
2. **Runtime**: modules chained into a *flow* that streams *gathers*, validated up front.
3. **Modules**: built-in processing steps, external SU/Madagascar programs (adapters),
   and plugins from other packages.
4. **Front ends**: job files and the CLI, plus a language server with Neovim and VS Code clients.

```
 job file (.job) ──► job.py (parse, $VAR expansion, wiz.env) ──► Flow
                                                               │
               planner (fuse in+sort, …) ◄────────────────────┤
                                                               ▼
     validate(): StreamInfo is passed module to module (static checks, no samples read)
                                                               ▼
     run(): Gathers are streamed depth first  in ─► mod ─► mod ─► … ─► out
                                                    │
                    built-in modules · adapters (SU/RSF subprocesses on pipes) · plugins
                                                               ▼
                             dataset.py (wiz directory)  /  su.py (SU files)
```

---

## 1. Storage layer

### Dataset format (`src/wiz/dataset.py`, spec in `docs/SPEC.md`)

A dataset is a **directory** (`name.wiz/`):

```
name.wiz/
  meta.json      ntr, nt, dt (ms), t0 (ms or null), vectors, sorted_by, attributes, history
  vectors/       <NAME>.f32: little-endian float32, shape (ntr, nt), row-major
  headers/       <name>.<type>: one little-endian column per attribute, length ntr
```

* **Vectors** are named sample arrays (`TRACE`, `RAW`, `MODEL`, …) that share ntr/nt/dt and
  the headers. Names are UPPER_CASE. `TRACE` is the default.
* **Attributes** are columnar trace headers. Names contain at least one lower-case letter, so
  they never collide with vector names. The only types are `i32 i64 f32 f64`. Names reuse SU
  keywords when the meaning matches.
* **Conventions**: every time is in ms (float). Coordinates and elevations are stored in
  physical units (f64), with the SU scalars applied.
* **`wiz_id`** (i64, hidden) is the per-trace identity, assigned at import and carried through
  every module. It is used to re-join headers after external programs. Traces created by a
  transform get fresh ids.
* **Order**: disk order is write order. Sorting is a permutation computed from the header
  columns, and `sorted_by` records the stored order. Its first key defines gathers.
* **Writes are atomic** (temp file or directory, then rename). Adding, renaming or deleting an
  attribute never rewrites the traces.
* `history` in meta.json records the ops (`su2wiz`, `wiz run`, `wiz attr`, `wiz upgrade`).
* Main API: `Dataset.open(path, "r"|"r+")`, `DatasetWriter` (appends chunks), `upgrade()`
  (migrates format 0.1 → 0.2), `WizError`.

### SU interchange (`src/wiz/su.py`)

* `su2wiz` / `wiz2su`, plus `SuFile` so jobs can read SU directly. SU → wiz → SU is
  **byte-identical** in either byte order. A real-data test enforces this.
* On import, scalars (`scalco`, `scalel`) are applied, `dt` goes from µs to ms, and time fields
  become f32 ms. Fields that are zero on every trace are not stored (a core set always is).
  On export, non-SU attributes are dropped.

### Helpers

* `expr.py`: a safe arithmetic expression language parsed with `ast`, never `eval`. Lower-case
  names are attributes and UPPER-case names are vectors. It provides `sqrt abs exp log sin cos
  tan arctan2 minimum maximum where floor ceil round`.
* `select.py`: trace selectors `list(key, v…)` and `range(key, min, max[, step])`, combined
  with AND. They are evaluated on header columns before any trace is read.
* `sorting.py`: stable sort permutations, gather runs, and ordered reads that touch the file
  in ascending order.
* `formatting.py`: number formatting for listings.
* `fxrank.py`: the f-x rank-reduction kernel (Hankel matrices, truncated or damped SVD,
  windows whose weights add up to one), numpy only.

---

## 2. Runtime (`src/wiz/runtime/`)

| file | role |
|---|---|
| `gather.py` | `Gather`: `key` (tuple or None), `headers` {name: array(ntr)}, `vectors` {NAME: float32 (ntr, nt)}, `attachments` (per-gather data passed to later modules, never written). `StreamInfo`: the static description of a stream (nt, dt, t0, attributes, vectors, sort_keys, grouped, origins, removed, open transform `domains`, `written` outputs) |
| `module.py` | `Module` base class, `Param` declarations, and the registry (`@register_module`, `get_module`, `list_modules`). `Module.describe()` is the single source of truth for docs, editor completion and `wiz modules --json` (`docs/descriptor.schema.json`) |
| `flow.py` | `Flow`: an ordered list of modules. `validate()` passes a `StreamInfo` through every module before any data moves. `run()` streams gathers **depth first**, so only a few gathers are alive at once. It times each module and writes progress, a summary table and `<job>.log` |
| `planner.py` | Rewrite rules (`@planner_rule`) that turn the user's module list into the steps that run. Example: `in` directly followed by a full `sort` becomes a `Fused` step that reads in sorted order |
| `effects.py` | Effects applied around every module: the universal `drop=VEC,...` parameter and origin tracking (who created each attribute or vector) |
| `errors.py` | `ParamError`, `JobError`/`JobWarning` located at file:line:col (`Span`, `Origin`, `RawValue`) |
| `parallel.py` | `OrderedWorkers`: a thread pool that returns results in input order, for modules that run external programs or GIL-releasing numpy work per gather |
| `plugins.py` | Loads built-in modules and plugins from the `wiz.modules` entry-point group |

### Module contract

```python
@register_module
class Scale(Module):
    "Multiply trace samples by a constant."
    name = "scale"
    trace_behavior = "1:1"        # 1:1 | reducing | generating | barrier | transform
    requires_gathers = False      # True: refuses an unsorted (ungrouped) stream
    params = (Param("factor", "float", default=1.0, help="multiplier"),)

    def validate(self, info: StreamInfo) -> StreamInfo: ...   # static checks, returns the output stream
    def process(self, gather):                                 # generator: yields output gathers
        gather.vectors["TRACE"] *= self.values["factor"]
        yield gather
    # also: generate() for sources, finish() to flush buffers, abort()
```

* **Param types**: `int float str bool ints floats strs keys expr selector path vector vectors`.
  Params can be limited to *actions* (`attributes add|delete|rename`). They can also be
  *tables*: one row per line in a job file, for values that vary such as time/velocity pairs.
  `allow_none`, `multiple`, `units`, and `suffix` (`NAME:suffix`) are also available.
* **Static validation** (`validate(static=True)`) reads no samples and compares no header
  values. Editors run it on every keystroke.
* **Gathers**: a gather is a run of consecutive traces sharing the primary sort key. An unsorted
  stream travels as arbitrary chunks (`grouped=False`).

---

## 3. Modules

### Built-in (`src/wiz/modules/`, registered when the package is imported)

| module | file | behavior |
|---|---|---|
| `in` / `out` | `io.py` | source / 1:1. `in` reads wiz or SU, with `select=`, `vectors=`, and `merge=vec(path, SRC, NEW)` to add vectors from another dataset matched on `match=` keys. `out` writes wiz or SU atomically and records history |
| `sort` | `sort.py` | `scope=gather` (streaming), fused into `in`, or a barrier that spills to a temporary dataset |
| `attributes` | `attributes.py` | add/delete/rename headers (expr, value, interpolated from a file). Also edits a dataset in place for `wiz attr` |
| `traces` | `traces.py` | compute/copy/rename/delete vectors (`expr="TRACE - MODEL"`) |
| `list` | `listing.py` | prints headers per trace or per gather. Also used by `wiz list` |
| `qcamp`, `autocorr` | `qc.py` | RMS in a window → attribute; autocorrelation appended after the last sample |
| `stats` | `stats.py` | statistics as Madagascar's sfattr computes them, over the stream, per gather or per trace. Also used by `wiz stats` |
| `mute` | `mute.py` | after sumute: above/below/inside/outside, with tapers |
| `stack` | `stack.py` | reducing: one trace per gather (after sustack). Every attribute is reduced, none dropped |
| `timegate`, `shift` | `timeaxis.py` | set the trace length; move samples along the time axis |
| `radon_demult` | `radon.py` | per gather, sfradon forward → mask → inverse |
| `rankreduce` | `rankreduce.py` | per gather, f-x rank reduction (mssa: truncated SVD; drr: damped) in tapered windows; kernel in `wiz/fxrank.py` (numpy only) |

### External programs, or "adapters" (`src/wiz/adapters/`, docs in `docs/ADAPTERS.md`)

* Each SU or Madagascar program is described by one **YAML descriptor** (`su/*.yaml`,
  `rsf/*.yaml`, schema in `docs/adapter.schema.json`). `$WIZ_ADAPTER_PATH` directories
  override the built-in ones. A module is registered only if its executable is found (PATH,
  `$CWPROOT/bin`, `$RSFROOT/bin`).
* `descriptor.py` parses and checks descriptors. Parameters in seconds are shown in ms.
* `module.py` contains `make_module_class(descriptor, exe)`, which builds a `Module` subclass
  for each descriptor. Every adapter takes `vector=` and `out=`.
* `pipe.py` runs a subprocess with writer, reader and stderr threads, so programs that read all
  input before writing don't deadlock.
* `sutrace.py` handles SU encode/decode. `wiz_id` travels in `unass0`/`unass1`. Only
  `headers_written` fields are read back, and 1:1 programs must return the same ids.
* `rsf.py` handles RSF streams on pipes (header, `\014\014\004`, float32). Axis 2 is the trace
  index or a regular attribute.
* `transform.py`: `trace_behavior: transform` (e.g. sfradon offsets ↔ p/q). Forward and inverse
  form a *domain* that is tracked in `StreamInfo.domains`.
* **Modes**: `stream` (one process for the whole flow) or `gather` (one process per gather).
  **Behaviors**: `1:1`, `reducing` (SU, e.g. sustack), `transform`.
* `draft.py` implements `wiz adapter draft-su|draft-rsf PROG`, which drafts a descriptor from
  the program's self-doc with `review: true` until someone has checked it.
* Built-in SU adapters: sugain, sufilter, sumute, sunmo, sufxdecon, sudipfilt, suradon, sushw,
  sustack, sustolt. Built-in Madagascar adapters: sfbandpass, sffxdecon, sfagc, sfradon, sfmutter.

### Plugins

Other packages contribute modules through the entry-point group `wiz.modules`. Example: the
private `srme` package provides `adapt_*` modules. `wiz modules` shows each module's source.

---

## 4. Front ends

### Job files (`src/wiz/job.py`)

```
in      file=$DATA/shots.wiz merge=vec(pred.wiz, TRACE, MODEL) select=range(fldr, 100, 200)
sort    keys=fldr,offset
traces  compute name=DIFF expr="TRACE - MODEL"
sunmo   vector=DIFF tnmo=0,1000 vnmo=1500,2000     # adapter
qcamp   vector=DIFF from=wb_twt-50 to=wb_twt+150 out=rms_diff drop=MODEL
out     file=demult.wiz
```

* A module starts at column 1, and indented lines continue it (or add table rows).
* `key=value` values are bare or `"quoted"`. `#` starts a comment.
* `$VAR` comes from the environment or from `wiz.env` next to the job. Relative paths
  resolve against the job's directory.
* `parse_job` produces `Step`s, `build_flow` produces a `Flow`, and `load_job` does both.
* The whole flow is validated before any trace is read. Errors look like
  `demo.job:5:12: qcamp: unknown parameter 'form' (did you mean 'from'?)`.

### CLI (`src/wiz/cli.py`)

`wiz info | su2wiz | wiz2su | upgrade | run [--dry-run] | modules [NAME] [--json|--markdown|--all]
| attr add|delete|rename | list | stats | adapter draft-su|draft-rsf | lsp [--check]`

### Language server (`src/wiz/lsp/`, `wiz lsp`)

* `analysis.py` (no pygls dependency): diagnostics, completion and hover, all based on static
  flow validation.
* `context.py`: a tolerant cursor-context scanner that never raises.
* `semantic.py`: semantic tokens (which names are vectors and which are attributes).
* `server.py`: a thin pygls layer (UTF-16 positions, debouncing, quick fixes).
* Clients: `editors/nvim` (Lua, ftdetect/syntax) and `editors/vscode` (TypeScript extension that
  starts `wiz lsp` and adds Run / Dry run commands).

---

## Repository layout

```
src/wiz/
  __init__.py      public API: open, Dataset, DatasetWriter, su2wiz, wiz2su, upgrade, WizError
  dataset.py su.py expr.py select.py sorting.py formatting.py fxrank.py job.py cli.py
  runtime/         gather, module, flow, planner, effects, errors, parallel, plugins
  modules/         built-in modules
  adapters/        descriptor, module, pipe, sutrace, rsf, transform, draft + su/*.yaml rsf/*.yaml
  lsp/             analysis, context, semantic, server
docs/              SPEC.md (format), ADAPTERS.md, CHANGELOG.md, *.schema.json
editors/           nvim/, vscode/
examples/          marmousi_qc.job, demultiple.job
tests/             pytest; synthetic datasets built with DatasetWriter; fake SU/RSF programs in tests/adapters/fakes
```

## Development rules

* Read `docs/SPEC.md` before changing `dataset.py` or `su.py`.
* Every feature needs tests. Prefer small synthetic datasets built with `wiz.DatasetWriter`.
  Run tests with `python -m pytest` (venv `~/.venvs/wiz`). Setting `WIZ_TEST_SU=file.su` adds
  the real-data tests.
* Never weaken the byte-identical SU round-trip test.
* Write atomically (temp file + rename). User code never writes `wiz_id`.
