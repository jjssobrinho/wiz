# wiz

Seismic processing framework built around the **wiz** trace format: SU/SEG-Y-like
traces with a columnar header store, so attributes can be added or removed
without rewriting the data. A dataset can hold several named sample arrays
(*vectors*, e.g. `TRACE`, `RAW`, `FILT`) sharing the same headers. Format details: [docs/SPEC.md](docs/SPEC.md);
changes: [docs/CHANGELOG.md](docs/CHANGELOG.md).

Status (wiz 0.4.0, writing format 0.2): named vectors, SU conversion, a streaming flow runtime driven by
job files, and the modules `in`, `out`, `sort`, `attributes`, `traces`, `list` and `qcamp`,
plus SU and Madagascar programs as modules (see *External programs*).
Datasets written by wiz 0.2.0 (format 0.1) open read-only; `wiz upgrade` migrates them.

## Install

wiz is installed from this checkout (it is not on PyPI: `pip install wiz` would
fetch an unrelated package). On a new computer, step by step (Ubuntu commands;
other Linux distributions differ only in step 1):

1. **System packages**: Python >= 3.10 with `venv`, and git.
   ```bash
   sudo apt install python3 python3-venv python3-pip git
   ```
2. **The code**, from the private GitHub repository
   [jjssobrinho/wiz](https://github.com/jjssobrinho/wiz). Cloning it needs an SSH
   key registered with that GitHub account; on a new computer create one and add
   it once (`gh auth login` offers to upload it, or paste `~/.ssh/id_ed25519.pub`
   into GitHub *Settings > SSH and GPG keys*):
   ```bash
   ssh-keygen -t ed25519                      # accept the defaults
   ssh -T git@github.com                      # "Hi jjssobrinho! ..." once the key is added
   git clone git@github.com:jjssobrinho/wiz.git ~/projects/wiz
   ```
3. **A virtual environment with wiz, the language server and the test tools.**
   The `lsp` extra is the language server (`pygls`), `test` adds pytest and
   jsonschema. `-e` (editable) makes code changes take effect without
   reinstalling.
   ```bash
   python3 -m venv ~/.venvs/wiz
   ~/.venvs/wiz/bin/pip install -e "$HOME/projects/wiz[lsp,test]"
   ```
4. **`wiz` on your PATH** (for the shell; editors get the full path, step 6).
   Either activate the venv in each shell (`source ~/.venvs/wiz/bin/activate`)
   or link the command once:
   ```bash
   mkdir -p ~/.local/bin && ln -sf ~/.venvs/wiz/bin/wiz ~/.local/bin/wiz
   # if ~/.local/bin is not on PATH yet, add to ~/.zshrc (or ~/.bashrc):
   export PATH="$HOME/.local/bin:$PATH"
   ```
5. **Check**:
   ```bash
   wiz lsp --check      # wiz lsp: ok (wiz 0.4.0, pygls 2.1.1, ...) and the command editors should use
   cd ~/projects/wiz && ~/.venvs/wiz/bin/python -m pytest
   ```
6. **Editor** (optional; diagnostics, completion, hover, quick fixes for job
   files). Give the editor the full path `~/.venvs/wiz/bin/wiz`: editors started
   from a desktop menu do not read `~/.zshrc`, so they may not find `wiz` on PATH.
   * Neovim >= 0.11: [editors/nvim](editors/nvim/README.md#install).
   * VS Code: [editors/vscode](editors/vscode/README.md#install) (needs Node.js >= 18 to build).
7. **Optional programs**, found when installed:
   * Seismic Unix: set `CWPROOT` (its programs are run from `$CWPROOT/bin` or PATH).
   * Madagascar: set `RSFROOT` (`$RSFROOT/bin` or PATH).
   * The SRME `adapt_*` modules: clone the srme package (private repository
     [jjssobrinho/srme](https://github.com/jjssobrinho/srme), same SSH key) and
     install it into the same venv; `wiz modules` then lists them with source `srme`.
     ```bash
     git clone git@github.com:jjssobrinho/srme.git ~/projects/srme
     ~/.venvs/wiz/bin/pip install -e ~/projects/srme
     ```

   `wiz modules --all` shows every module and, for SU and Madagascar programs, the
   ones that were not found.

Tests: `python -m pytest` runs the synthetic tests; `WIZ_TEST_SU=/path/to/shots.su
python -m pytest` adds the real-data tests (SU round trip, example job).

| problem | fix |
|---|---|
| `the language server needs pygls` | run the command the message prints (it installs into the Python that runs this wiz) |
| the editor shows no diagnostics / "wiz not found" | `wiz lsp --check` prints the full path to give the editor; Neovim: `:checkhealth vim.lsp`, VS Code: the "wiz" output channel |
| `externally-managed-environment` from pip | you ran the system pip; use `~/.venvs/wiz/bin/pip` (step 3) |
| `wiz: command not found` | step 4, or call `~/.venvs/wiz/bin/wiz` |

## Command line

```bash
wiz su2wiz marm.su marm.wiz             # convert (byte-identical round trip back to SU)
wiz su2wiz raw.su marm.wiz --vector RAW # ... into a named vector (default TRACE)
wiz info marm.wiz [--vector-stats]      # describe a dataset (vectors, attributes)
wiz wiz2su marm.wiz marm_back.su        # export vector TRACE; --vector NAME, --big-endian
wiz upgrade old.wiz                     # migrate a format 0.1 dataset in place

wiz run job.job [--dry-run]             # run a job file (see below)
wiz modules [NAME] [--markdown]         # list modules, describe one (JSON), or print the reference
wiz modules --json                      # every module's descriptor (docs/descriptor.schema.json)
wiz modules --all                       # ... plus adapters whose program is not installed
wiz adapter draft-su sukill             # draft an adapter descriptor from an SU self-doc
wiz adapter draft-rsf sfdip             # ... from Madagascar's Python self-doc
wiz lsp                                 # language server for job files (see Editor support)
wiz lsp --check                         # ... can it start? which command should editors use?

wiz stats marm.wiz                      # sample statistics of TRACE, as Madagascar's sfattr
wiz stats marm.wiz per=gather want=rms,max select="list(fldr, 1, 2)"

# headers only: nothing below reads or rewrites traces
wiz list marm.wiz keys=fldr,offset,wb_twt select="list(fldr, 1, 2)"
wiz attr add marm.wiz name=wb_twt units=ms expr="1000*sqrt((2*450)**2 + offset**2)/1500"
wiz attr add marm.wiz name=wb_pick units=ms file=wb.txt key=offset
wiz attr rename marm.wiz from=wb_pick to=wb_file
wiz attr delete marm.wiz names=wb_file

# disk housekeeping: datasets tagged to expire (out expire_days=N, or wiz expire)
wiz expire test.wiz --days 7            # expire 7 days from now; --never removes the tag
wiz clean ~/work                        # list expired datasets below ~/work, with sizes
wiz clean ~/work --delete               # ... and delete them
```

`wiz list` and `wiz attr` take the same parameters as the `list` and `attributes`
modules below (`wiz list` also takes `select=`). `wiz attr` edits columns in place,
in chunks, and records a history entry.

Nothing is deleted on its own: an expired dataset stays until `wiz clean --delete`
runs. To make that automatic, run it from cron, e.g. every night at 3:00
(`crontab -e`): `0 3 * * * /home/USER/.venvs/wiz/bin/wiz clean /data/work --delete`.
`wiz clean` does not follow symbolic links and only deletes directories that are wiz
datasets with an expiry in the past.

## Running jobs

A job file lists modules, each starting at column 1 and continued on indented lines. `wiz run` validates the whole flow before any
trace is read (parameters, attribute names, expressions, sort order, gather
requirements, output paths), then streams gathers through it one at a time.
[examples/marmousi_qc.job](examples/marmousi_qc.job):

Subtracting predicted multiples kept in a second dataset:

```
in     file=data.wiz merge=vec(pred_mult.wiz, TRACE, MODEL) select=range(fldr, 100, 200)
sort   keys=fldr,offset
traces compute name=DIFF expr="TRACE - MODEL"
qcamp  vector=DIFF from=wb_twt-50 to=wb_twt+150 out=rms_diff drop=MODEL
out    file=demult.wiz
```

The QC example:

```
in         file=$WIZ_TEST_SU select=range(tracf, 1, 9999, 10)
sort       keys=fldr,offset
attributes add name=wb_twt units=ms
           expr="1000*sqrt((2*450)**2 + offset**2)/1500"
qcamp      from=wb_twt-50 to=wb_twt+150 out=rms_wb summary=$TMP/rms.csv
list       keys=fldr,offset,wb_twt,rms_wb gathers=true
out        file=$TMP/marm_qc.wiz
```

```bash
WIZ_TEST_SU=/data/marm.su TMP=/tmp/qc wiz run examples/marmousi_qc.job --dry-run
WIZ_TEST_SU=/data/marm.su TMP=/tmp/qc wiz run examples/marmousi_qc.job
```

**Syntax**

* `module [action] key=value ...` — the action word only for modules that declare
  actions (`attributes add ...`).
* A module starts on a line beginning at column 1. Every following indented line
  continues it, so a module with many parameters can spread them over several
  lines (blank and comment lines in between are ignored):

  ```
  attributes add
      name=wb_twt units=ms
      expr="1000*sqrt((2*450)**2 + offset**2)/1500"
  ```
* Parameters that vary (for example with time) are *table* parameters: each line
  of the module's block is one row, so you write one time per line. A row must
  give every required column, at most once; optional columns take their default
  in rows that leave them out. The module reference marks them
  "(table `name`: one row per line)".

  ```
  gain                      # a module whose time and scale form a table
      time=0     scale=1
      time=1500  scale=4
  ```
* Values are bare (no spaces, except inside balanced parentheses, so
  `select=range(tracf, 1, 120, 10)` is one value) or `"double quoted"` (`\"` and
  `\\` escape). `#` starts a comment; a trailing `\` continues the line.
* `$VAR` and `${VAR}` are replaced by environment variables before tokenizing
  (not inside comments); `$$` is a literal `$`; an undefined variable is an error.
  Quote values whose variables may contain spaces: `file="$TMP/out.wiz"`.
* Variables can also come from a file named `wiz.env` next to the job: one
  `KEY=VALUE` per line, `#` starts a comment line. Values are taken literally (no
  quotes removed, no `$` expanded). A variable set in the process environment wins
  over the same name in `wiz.env`:
  ```
  # wiz.env
  DATA=/projects/marmousi/data
  TMP=/scratch/wiz
  ```
* Relative paths are resolved against the job file's directory.
* `expr` values are safe arithmetic over attributes: numbers, attribute names,
  `+ - * / ** %`, comparisons (true = 1), and `sqrt abs exp log sin cos tan arctan2
  minimum maximum where floor ceil round`. Nothing else is evaluated.
* Selectors: `list(key, v1, v2, ...)` and `range(key, min, max[, step])`; several
  are ANDed (separate with `;` or repeat the parameter).

**Running**

* `--dry-run` validates only and prints each module with its configured parameters
  and the stream after it (attributes, sort keys, grouped or not).
* Progress goes to stderr at most every 2 s, followed by a summary table (gathers
  and traces in/out and seconds per step). On a terminal the progress is that
  table, kept below the log messages and updated in place about every second, so
  you can see how far the gathers have got through each step (a `sort` holds
  them until its input is read; a short terminal shows the first steps that
  fit). The progress lines and the summary are also
  written to `<job>.log` next to the job file, after a copy of the job text.
* Gathers carry every vector of the stream. `in` reads all vectors of its dataset
  (or `vectors=A,B`) and can add vectors of other datasets with
  `merge=vec(path, SOURCE, NEW)`: same number of traces, matched trace by trace on
  `match=` keys (default `fldr,tracf`), checked before any trace is read. Attributes
  always come from the primary dataset.
* `traces compute name=DIFF expr="TRACE - MODEL"` creates vectors from expressions
  (`copy`, `rename` and `delete` too). In expressions UPPER-case names are vectors and
  lower-case names attributes (one value per trace); division by zero gives 0 and is
  counted in the log.
* Every module accepts `drop=A,B` to remove vectors after it; a later reference to a
  dropped vector fails validation and names the module that removed it.
* `out` writes all vectors (or `vectors=`); SU output takes one (`vector=`, default
  `TRACE`) and warns about the rest.
* Gathers are runs of traces sharing the primary sort key. Modules that need them
  (`sort scope=gather`, `list gathers=true`, `qcamp summary=`) refuse an unsorted
  stream at validation, telling you to add a `sort`.
* The planner rewrites the flow before validation: a full `sort` directly after `in`
  is fused into it (`in` reads traces in sorted order, merged vectors included;
  nothing is buffered). `--dry-run` and the run summary show each step's behavior
  (`1:1`, `barrier`, `fused`, `transform (forward)`, ...). Any
  other full sort spills to a temporary dataset (`tmpdir=`), removed afterwards.
* `out` replaces an existing output unless `overwrite=false`, writes
  atomically, keeps `wiz_id` and the stream's sort order, and records the job file
  and the full module list in the dataset history. A failed run leaves no output.
* Errors point at the file position, e.g.
  `demo.job:5:12: qcamp: unknown parameter 'form' (did you mean 'from'?)`.

## Module reference

Generated from the module descriptors (`wiz modules --markdown`); `wiz modules NAME`
prints the same information as JSON.

<!-- modules:begin -->
Every module also accepts:

| parameter | type | description |
|-----------|------|-------------|
| `drop` | vectors | vectors to remove from the stream after this module |

### `attributes`

Add, delete or rename trace attributes. (trace behavior `1:1`; actions `add`, `delete`, `rename`)

* `attributes add`: Add an attribute: a constant, an expression over attributes, or values interpolated from a file.
* `attributes delete`: Delete attributes.
* `attributes rename`: Rename an attribute.

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `name` **required** | str |  | new attribute name [add] |
| `type` | str | `f32` | column type (one of `i32`, `i64`, `f32`, `f64`) [add] |
| `units` | str |  | units, e.g. ms or m [add] |
| `expr` | expr |  | expression over attributes [add] |
| `value` | float |  | constant value [add] |
| `file` | path |  | two-column text file (key value), interpolated linearly at key= [add] |
| `key` | str |  | attribute to interpolate file= at [add] |
| `names` **required** | keys |  | attributes to delete [delete] |
| `from` **required** | str |  | current name [rename] |
| `to` **required** | str |  | new name [rename] |
| `overwrite` | bool | `false` | replace an existing attribute of the new name [add, rename] |

```
attributes add name=t_direct expr=abs(offset)/1.5 units=ms
attributes add name=line value=1001 type=i32
attributes add name=wb file=wb.txt key=cdp units=ms
attributes delete names=wb_twt
attributes rename from=offset to=dist
```

### `autocorr`

Append each trace's autocorrelation (a window of it, lag 0 in the middle) after its last sample. (trace behavior `1:1`)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `length` **required** | float |  | length appended to the traces, lags -length/2 .. +length/2 with lag 0 at the last time + length/2; a multiple of 2*dt |
| `vectors` | vectors |  | vectors autocorrelated (default: TRACE); the others get zeros appended |
| `from` | expr |  | window start in ms: a number, attribute or expression (default: the trace start) |
| `to` | expr |  | window end in ms, inclusive (default: the trace end) |
| `scale` | str | `peak` | peak: lag 0 equals the trace's largest absolute amplitude (displays with the data); one: lag 0 = 1; none: the raw sums (one of `peak`, `one`, `none`) |

```
autocorr length=1000
autocorr length=1000 from=wb_twt to=wb_twt+2000 vectors=TRACE,MODEL
autocorr length=500 scale=one
```

### `in`

Read traces from a wiz dataset or an SU file, optionally merging vectors of others. (source)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `file` **required** | path |  | wiz dataset (directory) or SU file |
| `select` | selector |  | list(key, v1, ...) or range(key, min, max[, step]); several are ANDed (repeat select= or separate with ';') (repeatable) |
| `chunk` | int | `1000` | traces per chunk when the input has no sort order |
| `vectors` | vectors |  | vectors of the dataset to read (default: all) |
| `merge` | str |  | vec(path, SOURCE_VECTOR, NEW_NAME): add a vector of another dataset (wiz or SU, same traces), matched trace by trace (repeatable) |
| `match` | keys |  | keys whose values must agree between merged datasets, trace by trace (default: fldr,tracf) |

```
in file=shots.wiz
in file=shots.su select=list(fldr, 1, 10, 55)
in file=shots.wiz merge=vec(model.wiz, TRACE, MODEL) match=fldr,tracf
```

### `list`

Print attribute values per trace (or per gather); gathers pass through. (trace behavior `1:1`)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `keys` **required** | keys |  | attributes to print |
| `every` | int | `1` | print every Nth trace (every Nth gather with gathers=true) |
| `gathers` | bool | `false` | one line per gather: key, trace count, min and max of each other key |
| `digits` | int | `5` | significant digits of floating-point values |
| `file` | path |  | write to this file instead of stdout |

```
list keys=fldr,tracf,offset every=10
list keys=fldr,offset gathers=true
```

### `mute`

Mute above, below, inside or outside a time curve, with a taper (after SU's sumute). (trace behavior `1:1`)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `side` | str | `above` | mute above (earlier than) or below the time, inside the band from..to, or outside it (keep only the band) (one of `above`, `below`, `inside`, `outside`) |
| `time` | expr |  | mute time for side=above/below: a number, attribute or expression, e.g. wb_twt-100 |
| `from` | expr |  | band start for side=inside/outside |
| `to` | expr |  | band end for side=inside/outside |
| `x` | float |  | curve position (value of key); rows in increasing x (table `curve`: one row per line) |
| `t` | float |  | curve time at x; linear between rows, constant beyond the ends (table `curve`: one row per line) |
| `twindow` | float |  | band width at x for side=inside/outside: the band is t -+ twindow/2 (table `curve`: one row per line) |
| `key` | str |  | attribute giving x for the curve (default: offset) |
| `absolute` | bool | `true` | use \|key\| for the curve |
| `taper` | float | `0.0` | taper length |
| `taper_shape` | str | `cosine` | cosine (sin^2, as sumute), linear, sine (power-complementary) or blackman (smoothest) (one of `cosine`, `linear`, `sine`, `blackman`) |
| `taper_at` | str | `data` | where the taper lies: in the kept data next to the mute time (as sumute), inside the muted zone, or centered on the time (one of `data`, `mute`, `center`) |
| `vectors` | vectors |  | vectors to mute, e.g. TRACE or TRACE,MODEL (required unless apply=false) |
| `mask` | str |  | also output the weights (0..1) as this new vector |
| `apply` | bool | `true` | multiply the vectors by the weights (false: output the mask only) |
| `set_headers` | bool | `true` | store the mute time in muts (side=above) or mute (side=below), f32 ms, as sumute |

```
mute side=above time=wb_twt-100 taper=50 vectors=TRACE
mute side=outside from=wb_twt-50 to=wb_twt+400 taper=30 vectors=TRACE,MODEL mask=MUTE_W
mute side=above key=offset taper=20 vectors=TRACE
        x=0     t=200
        x=3000  t=1800
mute side=inside from=abs(offset)/0.33-50 to=abs(offset)/0.33+50 vectors=TRACE
```

### `out`

Write the stream to a wiz dataset or an SU file; gathers pass through. (trace behavior `1:1`)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `file` **required** | path |  | output path |
| `format` | str |  | wiz or su; default from the extension (.su), else wiz (one of `wiz`, `su`) |
| `drop_attributes` | keys |  | attributes to leave out |
| `overwrite` | bool | `true` | replace an existing output (false: refuse) |
| `vectors` | vectors |  | vectors to write (wiz output; default: all) |
| `vector` | vector |  | the one vector an SU output exports (default: TRACE) |
| `expire_days` | float |  | tag the dataset to expire this many days after the run; `wiz clean DIR` deletes expired datasets (wiz output; default: never expires) |

```
out file=result.wiz
out file=model.su vector=MODEL
out file=qc.wiz vectors=TRACE drop_attributes=wb_twt
out file=scratch.wiz expire_days=7
```

### `qcamp`

RMS amplitude between two times per trace, stored as a new attribute. (trace behavior `1:1`)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `from` **required** | expr |  | window start in ms: a number, attribute or expression |
| `to` **required** | expr |  | window end in ms (inclusive) |
| `out` **required** | str |  | name of the new f32 attribute |
| `vector` | vector | `TRACE` | the vector to measure |
| `summary` | path |  | CSV with one row per gather: key, ntr, mean/median RMS, NaN count |

```
qcamp from=wb_twt to=wb_twt+200 out=rms_wb
qcamp from=100 to=400 out=rms_model vector=MODEL summary=rms.csv
```

### `radon_demult`

Radon demultiple (Madagascar sfradon): forward transform, a mask at cut=, and the inverse back to the gather's offsets. Parabolic Radon expects NMO-corrected gathers. (trace behavior `1:1`; requires gathers)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `type` | str | `parabolic` | parabolic: moveout q at the reference offset x0, for NMO-corrected gathers; linear: slowness p (tau-p) (one of `parabolic`, `linear`) |
| `x0` | float |  | reference offset of q (parabolic; required) |
| `qmin` | float |  | smallest moveout at x0 (parabolic) |
| `qmax` | float |  | largest moveout at x0 (parabolic) |
| `nq` | int |  | number of q values (parabolic) |
| `pmin` | float |  | smallest slowness (linear) |
| `pmax` | float |  | largest slowness (linear) |
| `np` | int |  | number of p values (linear) |
| `cut` **required** | float |  | q (ms) or p (s/km) separating primaries (below) from multiples (above): after NMO with primary velocities multiples are under-corrected, at larger moveout |
| `taper` | float | `0.0` | width of the cosine ramp centered on cut (same units); the two keep= sides get complementary weights |
| `keep` | str | `multiples` | which side of cut the inverse rebuilds (for data minus multiples, subtract keep=multiples with traces compute) (one of `multiples`, `primaries`) |
| `inversion` | str | `hires` | hires: least squares plus sparseness sharpening (sfradon's default; about 10 times slower than ls); ls: damped least squares; adjoint: no inversion (one of `hires`, `ls`, `adjoint`) |
| `eps` | float | `1.0` | damping of the least-squares inverse (hires, ls) |
| `ns` | int | `1` | number of sharpening cycles (hires) |
| `niter` | int | `100` | conjugate-gradient iterations (hires) |
| `tol` | float | `1e-06` | inversion tolerance (hires) |
| `perc` | float | `50.0` | percentage for sharpening (hires) |
| `fact` | float | `0.5` | factor for sharpening (hires) |
| `vector` | vector | `TRACE` | the vector to transform |
| `out` **required** | str |  | new vector receiving the result |
| `workers` | int | `1` | gathers transformed at once (sfradon processes in parallel); the results and the log are the same as with 1 |

```
radon_demult type=parabolic x0=3000 qmin=-100 qmax=500 nq=121 cut=60 taper=20 out=MULT
radon_demult type=linear pmin=-0.5 pmax=0.5 np=101 cut=0.1 keep=primaries out=PRIM_RT
```

### `rankreduce`

Random-noise attenuation by f-x rank reduction per gather: truncated SVD of each frequency slice's Hankel matrix (mssa), or damped (drr), in overlapping windows. (trace behavior `1:1`; requires gathers)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `method` | str | `drr` | mssa: truncated SVD (Oropeza & Sacchi 2011); drr: the kept singular values damped as well (Huang et al. 2016), removing the residual noise mssa leaves; try mssa when drr removes too much signal (one of `mssa`, `drr`) |
| `rank` | int | `3` | singular values kept: roughly the number of distinct local dips per window; raise it if signal leaks into noise=, lower it if noise remains |
| `damping` | float | `4.0` | damping factor K (drr only): s_i * (1 - (s_rank+1 / s_i)^K); smaller damps more, large gives mssa; lower it if noise remains, raise it if signal leaks into noise= |
| `fmin` | float | `0.0` | lowest frequency processed; frequencies outside fmin..fmax pass unchanged; raise it to keep low-frequency signal out of the reduction |
| `fmax` | float |  | highest frequency processed (default: Nyquist); set it near the top of the signal band to save time above it (`none` allowed) |
| `twin` | float | `500.0` | time window length (rounded to whole samples); shorten it where events curve, so they look linear within a window |
| `tover` | float | `100.0` | time window overlap; raise it (up to half of twin) if window edges show |
| `xwin` | int | `30` | spatial window length (at least 2*rank+1); narrow it where dips change across the gather, widen it with rank |
| `xover` | int | `10` | spatial window overlap; raise it (up to half of xwin) if window edges show |
| `taper` | str | `cosine` | ramp across window overlaps; the merged weights add up to one; rarely needs changing (one of `cosine`, `linear`, `sine`, `blackman`) |
| `vector` | vector | `TRACE` | the vector to denoise; any vector of the stream, e.g. a model |
| `out` | str |  | vector receiving the result (default: overwrite vector); set it to keep the input for comparison (`none` allowed) |
| `noise` | str |  | also output the removed part (vector - out) as this new vector; check it for signal (coherent events) when adjusting rank and damping |
| `workers` | int | `1` | gathers processed at once (threads); the results and the log are the same as with 1; gains level off well below the number of cores (4 ran about 2.5 times faster than 1 on 12 cores); time a few values |

```
rankreduce method=mssa rank=3 fmax=80 noise=NOISE
rankreduce method=drr rank=3 damping=4 twin=400 tover=80 xwin=30 xover=8 out=DRR
```

### `shift`

Shift the samples in time (later if positive); zeros fill in, nothing wraps. (trace behavior `1:1`)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `time` **required** | expr |  | shift in ms (positive: later): a number, attribute or expression, a whole number of samples on every trace |
| `vectors` | vectors |  | vectors to shift (default: all) |
| `attributes` | keys |  | time attributes (ms) shifted by the same amount, e.g. wb_twt |

```
shift time=500
shift time=-500 vectors=TRACE
shift time=-round(wb_twt/2)*2 attributes=wb_twt
```

### `sort`

Sort traces by keys; the first key defines the gathers. (trace behavior `barrier` (param-dependent))

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `keys` **required** | keys |  | sort keys, '-' prefix for descending; the first key defines gathers |
| `scope` | str | `all` | all: sort the whole stream; gather: reorder inside each gather only (one of `all`, `gather`) |
| `tmpdir` | path |  | directory for the temporary dataset of a full sort (default: system temp) |

```
sort keys=fldr,offset
sort keys=fldr,-offset scope=gather
```

### `stack`

Stack each gather to one trace (after SU's sustack), reducing every attribute. (trace behavior `reducing`; requires gathers)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `normpow` | float | `1.0` | divide each sample by the number of non-zero values stacked to this power (0: no division), as sustack |
| `reduce` | strs |  | name:rule for attributes that vary within a gather, rule one of mean, median, min, max, first, last, sum (default: mean for floats, first for integers; offset is 0 unless given here) |

```
stack
stack normpow=0 reduce=offset:max,wb_twt:median
```

### `stats`

Sample statistics of a vector (after Madagascar's sfattr): over the whole stream, per gather, or per trace as attributes; gathers pass through. (trace behavior `1:1`)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `vector` | vector | `TRACE` | the vector measured |
| `want` | strs | `all` | statistics, as sfattr: rms, mean, norm, var, std, max, min, nonzero, samples; short (% zeros, min, max); all (every one but short) (one of `rms`, `mean`, `norm`, `var`, `std`, `max`, `min`, `nonzero`, `samples`, `short`, `all`) |
| `lval` | int | `2` | order of the norm: (sum \|x\|^lval)^(1/lval); 0 counts non-zero samples |
| `per` | str | `all` | all: one report for the stream (sfattr); gather: one per gather; trace: values stored as attributes (out=) (one of `all`, `gather`, `trace`) |
| `from` | expr |  | window start: a number, attribute or expression (with to=) |
| `to` | expr |  | window end, inclusive (with from=) |
| `summary` | path |  | CSV of the report (per=all: one row; per=gather: one row per gather) |
| `out` | str |  | per=trace: prefix of the new attributes (out=m: m_rms, m_max, ...) |

```
stats vector=TRACE
stats vector=TRACE per=gather summary=stats.csv
stats vector=MODEL per=trace want=rms,max out=m
stats vector=TRACE from=wb_twt to=wb_twt+500 want=rms,max,min
```

### `timegate`

Extend (zeros at the end) or cut the traces to end at a given time. (trace behavior `1:1`)

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `time` **required** | float |  | time of the last sample (the length wiz info shows); on the sample grid, after t0 |

```
timegate time=4500
timegate time=3500
```

### `traces`

Compute, copy, rename or delete vectors (sample arrays) in the stream. (trace behavior `1:1`; actions `compute`, `copy`, `rename`, `delete`)

* `traces compute`: Compute a new vector from an expression over vectors and attributes.
* `traces copy`: Copy a vector under a new name.
* `traces rename`: Rename a vector.
* `traces delete`: Delete vectors from the stream.

| parameter | type | default | description |
|-----------|------|---------|-------------|
| `name` **required** | str |  | vector to create [compute] |
| `expr` **required** | expr |  | expression over vectors (UPPER case) and attributes (lower case); division by zero gives 0 [compute] |
| `from` **required** | vector |  | source vector [copy, rename] |
| `to` **required** | str |  | new vector name [copy, rename] |
| `names` **required** | vectors |  | vectors to delete [delete] |
| `overwrite` | bool | `false` | replace an existing vector of the new name [compute, copy, rename] |

```
traces compute name=PRIM expr=TRACE-MODEL
traces compute name=GAINED expr=TRACE*(offset/1000)**2
traces copy from=TRACE to=RAW
traces rename from=MODEL to=MULT
traces delete names=MODEL
```
<!-- modules:end -->

### Statistics: `stats` and Madagascar's `sfattr`

`stats` (and `wiz stats`) computes `sfattr`'s statistics with its names and
definitions (`want=rms,mean,norm,var,std,max,min,nonzero,samples,short`,
`lval=`), checked against the real program, in one pass and without an external
process. Differences: positions are traces and times (`max = 0.0686 at wiz_id
21053 (channel 78, offset 2075), t = 1828 ms`) instead of array indices; the
variance is accumulated stably (sfattr's `sum(x^2) - n*mean^2` loses digits on
data with a large mean); NaN and inf samples are left out and counted.

```
stats vector=TRACE                                  # per=all (default): one report, as sfattr
stats vector=TRACE per=gather summary=stats.csv     # a report line and CSV row per gather
stats vector=MODEL per=trace want=rms,max out=m     # attributes m_rms, m_max per trace
stats vector=TRACE from=wb_twt to=wb_twt+500        # a time window, as qcamp
```

### Muting: `mute` and SU's `sumute`

`mute` does what `sumute` does, in ms, with times from any attribute expression.
`vectors=` has no default: name the vectors to mute (`apply=false mask=NAME` mutes
nothing and only outputs the weights):

```
mute side=above time=wb_twt-100 taper=50 vectors=TRACE      # above an attribute curve
mute side=above key=offset taper=20 vectors=TRACE            # sumute mode=0: an x/t table
        x=0     t=200
        x=3000  t=1800
mute side=inside from=abs(offset)/0.33-50 to=abs(offset)/0.33+50 vectors=TRACE  # mode=2
mute side=outside from=wb_twt-50 to=wb_twt+400 taper=30 vectors=TRACE,MODEL mask=MUTE_W
```

| sumute | mute |
|--------|------|
| `mode=0` / `mode=1`, `xmute=` `tmute=` | `side=above` / `below` with `x=` `t=` rows (ms) |
| `hmute=key` | `time=key` |
| `mode=2` (line), `mode=3` (hyperbola) | `side=inside from=c-w/2 to=c+w/2`, c = `tm0+abs(offset)/v` or `sqrt(tm0**2+(offset/v)**2)` (v in m/ms) |
| `mode=4`, `twindow=` | `side=inside` with `x=` `t=` `twindow=` rows |
| `ntaper=N` | `taper=` N·dt ms, `taper_shape=cosine` (sumute's sin²), `taper_at=data` |
| writes `muts` / `mute` | the same (`set_headers=true`), as f32 ms |

New: `side=outside` (keep only a band), `taper_at=mute|center`, the shapes
`linear`, `sine` (power-complementary) and `blackman`, several `vectors=` muted
alike, and `mask=` (the weights as a vector; `apply=false` outputs only the mask).

Differences from sumute, which `tests/test_mute.py` checks against the real program:
mute times are not rounded to samples; the sample at the mute time is muted on every
side (sumute keeps it for `mode=0`); `|key|` is taken before the curve lookup
(sumute takes it after, so negative offsets fall off the curve); beyond the table
ends the time stays constant (sumute uses the trace start time on the left). Not
copied: sumute's `mode=4` width lookup at an uninitialized position (only constant
`twindow` works there), its taper writing past the trace end, and the binary
`xfile`/`tfile` inputs.

### Stacking: `stack` and SU's `sustack`

`stack` stacks each gather to one trace with sustack's samples (sum, each sample
divided by the number of non-zero values stacked to the power `normpow`), on every
vector, and keeps every attribute. The `sustack` adapter only sees SU header
fields, so it drops custom attributes (`wb_twt`, `shot`, ...); `stack` reduces
them: a value shared by the whole gather is kept exactly, one that varies is
reduced by `mean` (floats) or `first` (integers, as sustack's header), or by the
rule given in `reduce=name:rule` (`mean`, `median`, `min`, `max`, `first`, `last`,
`sum`). The log lists the attributes that varied and how they were reduced.

```
sort keys=cdp,offset
stack                                       # nhs = fold, offset = 0, as sustack
stack normpow=0 reduce=offset:max,wb_twt:median
```

As sustack: `nhs` is the fold, `tracl` counts the output traces, `offset` is 0
unless reduced by a rule (or the gather key). Differences: the fold adds up the
`nhs` of every stacked trace (sustack only the first's), stacked traces get fresh
`wiz_id`s, and gathers are the stream's (sort on the key to stack on; there is no
`key=`). `tests/test_stack.py` checks the samples against sustack.

### Time axis: `timegate` and `shift`

`timegate time=T` sets the time of the last sample (the length `wiz info` shows):
zeros are added at the end, or the samples after `T` are dropped; `t0` stays.
`shift time=S` moves the samples `S` ms later (earlier if negative) on the same
axis: zeros fill in, and what moves past either end is lost, never wrapped (both
log a warning when non-zero samples are lost). Shifts are whole samples, so a
shift and its negative give back the data exactly; `time=` may be an expression
per trace, rounded to the grid by hand (`time=-round(wb_twt/4)*4`), and
`attributes=wb_twt` moves time attributes along. To make room around the data
and take it away again:

```
timegate time=4500      # 3500 ms -> 4500 ms
shift time=500          # the data now from 500 to 4000 ms
...                     # processing that needs room above the data
shift time=-500
timegate time=3500      # the original traces
```

`autocorr length=L` appends each trace's autocorrelation the same way (lag 0 at
the last time + L/2, in `ac_lag0`); `timegate` at the original end takes it away.

Unlike a transform's `tpad=`, which moves `t0`, these keep `t0`: the times of the
samples are the same, the data sits elsewhere on them.

### Random noise: `rankreduce`

`rankreduce` attenuates random noise per gather by f-x rank reduction: in each
window of `twin` ms by `xwin` traces, every frequency slice is replaced by a
low-rank approximation of its Hankel matrix (`method=mssa`, Oropeza & Sacchi
2011), with the kept singular values damped as well by default (`method=drr`,
Huang et al. 2016). It needs gathers whose events are locally linear, so sort
first; `noise=NOISE` keeps what was removed, the first thing to look at:

```
sort        keys=fldr,offset
rankreduce  noise=NOISE
qcamp       from=500 to=3000 out=rms_noise vector=NOISE
```

[`examples/rankreduce_qc.job`](examples/rankreduce_qc.job) is the full flow.
Coherent events in `NOISE` mean signal is being removed: raise `rank` (or
`damping`), or shorten `twin`/`xwin` where events curve. Noise left in the
output: lower `damping`, or `rank`.

The defaults (`method=drr rank=3 damping=4 twin=500 tover=100 xwin=30
xover=10`) were checked on one controlled dataset only: a Marmousi-style
synthetic (240 shots x 114 channels, 876 samples at 4 ms) with added random
noise and its noise-free reference, scored by SNR gain against that reference
(`tools/tune_rankreduce.py`, report in `tools/tune_rankreduce_report.md`). There
they gain about 6 dB on common-channel gathers and 3 dB on shot gathers; the
noise was spiky, varied from shot to shot and sat mostly below 10 Hz. Take them
as a starting point for other data, not as tuned values.

## Python

```python
import numpy as np
import wiz

ds = wiz.open("marm.wiz", "r+")
off = ds.header("offset")                      # memmapped column
wb = np.sqrt(1300.0**2 + off**2) / 1500 * 1000  # e.g. water-bottom twt, ms
ds.add_attribute("wb_twt", wb, type="f32", units="ms")

order = np.lexsort((ds.header("offset"), ds.header("fldr")))  # sort by fldr, offset
vecs, hdr = ds.read(order[:240], names=["fldr", "offset", "wb_twt"])   # vecs["TRACE"]

with wiz.DatasetWriter("new.wiz", nt=ds.nt, dt=ds.dt, sorted_by=["fldr", "offset"]) as w:
    w.append(vecs, hdr)                       # or w.append(array, hdr) for TRACE alone

ds.add_vector("SQUARED", np.square(ds.traces))  # vectors: add/delete/rename_vector
ds.vectors()                                    # {"TRACE": {"type": "f32"}, "SQUARED": ...}
```

Flows can also be built in Python:

```python
from wiz.job import load_job
from wiz.modules.io import In, Out
from wiz.modules.sort import Sort
from wiz.runtime import Flow

Flow([In(file="marm.wiz"), Sort(keys="cdp,-offset"), Out(file="cdp.wiz")]).run()
load_job("demo.job").run(log_path="demo.log")
```

For editors and other tools:

```python
flow = load_job("demo.job")
flow.validate(static=True)     # every check that reads no samples and compares no
                               # header values (reads meta.json and SU layouts only)
flow.stream_at(12)             # StreamInfo entering the module at line 12 (None: the
                               # source); later modules are not validated
```

Every `JobError` has `.span` (line, col, end_col; end exclusive): the value for a
bad value, the key for an unknown key, the module name for a module-level problem.

## Editor support

`wiz lsp` is a language server for job files (language id `wizjob`, files `*.job`),
speaking LSP over stdio. It needs the `lsp` extra (*Install*, step 3);
`wiz lsp --check` tells whether it can start and which command editors should use.

For VS Code there is a small extension in [editors/vscode](editors/vscode/README.md)
(highlighting, the language server, Run / Dry run commands). For Neovim >= 0.11
there is a Lua plugin in [editors/nvim](editors/nvim/README.md) (the same, with
`:WizRun` / `:WizDryRun`).

* Diagnostics as you type (300 ms after the last change): every syntax and
  parameter error, the first validation error, and warnings such as a selection
  that matches no traces or attributes an SU output cannot hold. Validation is
  static: no trace sample is read (only `meta.json`, SU layouts and, for
  `select=`, the selected header columns). A missing parameter quotes the
  module's example (`e.g. traces compute name=PRIM expr=TRACE-MODEL`), and a
  slip such as `traces compute PRIM=TRACE-MODEL` or `traces delete MODEL` says
  what was meant and offers it as a quick fix (code action).
* Completion: modules (with their required parameters as snippet tab stops
  holding the example's values, one item per action), parameters not yet used, choices, the vectors and attributes
  of the stream at that line (including ones created and dropped above it),
  `list(...)`/`range(...)` selectors, expression functions, paths (datasets and SU
  files first), and `$` variables from the environment and `wiz.env`. It keeps
  working on lines with errors.
* Hover: a module's (or action's) help, its parameters as a list and its
  examples; a parameter's type, default, units and help; and for an attribute
  or vector its type, units and where it came from (an input file or the line
  that created it). Every module declares `examples` (job lines) and, per
  action, `action_help`; both are in `wiz modules NAME` and the reference above.
* Semantic highlighting (`textDocument/semanticTokens/full` and `/range`):
  names are colored from what validation knows, not from patterns. A name is a
  vector or an attribute exactly when completion would offer it there. Unknown
  names get no token, since a diagnostic covers them. Lines with errors still
  get their module and key tokens. Comments, strings, numbers and operators are
  left to the editor's grammar, but names inside quoted expressions
  (`expr="TRACE - MODEL*scale"`) are tokenized. The legend is stable (indices
  are only ever appended):

  | token type  | what                                                      |
  |-------------|-----------------------------------------------------------|
  | `module`    | module name (custom; VS Code superType `function`)         |
  | `action`    | `attributes add`, `traces compute`, … (custom; `keyword`)  |
  | `parameter` | key before `=`                                             |
  | `vector`    | vector name, anywhere in a value (custom; `variable`)      |
  | `attribute` | attribute name (custom; `property`)                        |
  | `function`  | `list`, `range`, `vec` and expression functions            |
  | `macro`     | `$VAR`, `${VAR}`                                           |

  | modifier         | where                                                                  |
  |------------------|------------------------------------------------------------------------|
  | `declaration`    | a vector or attribute created here (`name=`, `out=`, `to=`, a module's own `primaries=`, the new name in `merge=vec(...)`) |
  | `modification`   | an existing one overwritten here (`overwrite=true`, `out=` equal to `vector=`, the `vectors=` that `mute` rewrites) |
  | `defaultLibrary` | a builtin module (not a plugin or adapter)                             |
  | `dropped`        | names in `drop=` and `traces delete names=`, and any later reference to a vector removed from the stream (custom) |

  Declarations and modifications are read from the stream's origins: a name a
  module's `str` parameter gives is a declaration if the module created it, and
  a modification if it was already there and the module rewrote it; a name in a
  `vector`/`vectors` parameter is a modification if the module rewrote it. Tokens and
  diagnostics share one cached validation.

Neovim (the plugin in [editors/nvim](editors/nvim/README.md) does this and more;
without it):

```lua
vim.filetype.add({ extension = { job = "wizjob" } })
vim.api.nvim_create_autocmd("FileType", {
  pattern = "wizjob",
  callback = function(ev)
    vim.lsp.start({ name = "wiz", cmd = { "wiz", "lsp" },
                    root_dir = vim.fs.dirname(ev.file) })
  end,
})
```

Helix (`languages.toml`):

```toml
[language-server.wiz]
command = "wiz"
args = ["lsp"]

[[language]]
name = "wizjob"
scope = "source.wizjob"
file-types = ["job"]
comment-token = "#"
language-servers = ["wiz"]
```

## External programs (SU, Madagascar)

SU and Madagascar programs run as ordinary modules in a job, next to native
modules and plugins.

```
sfbandpass  vector=TRACE flo=3 fhi=60           # Madagascar, one process per gather
sugain      vector=PRIM tpow=2 out=PRIM_G       # SU, one process for the whole flow
sunmo       vector=PRIM_G tnmo=0,600,1400 vnmo=1500,1500,1740
sustack     key=cdp                             # SU, fewer traces out than in
```

**How adapters work.** Each program is described by a YAML file: its parameters,
units, the headers it reads and writes, and how it runs. wiz turns the file into a
module, so `wiz modules`, `wiz run --dry-run` and the editor (completion, hover,
errors) treat it like any other module. A module is registered only when its
program is installed: on `PATH`, in `$CWPROOT/bin` (SU) or in `$RSFROOT/bin`
(Madagascar). `wiz modules --all` also lists the ones that are missing, with the
reason.

wiz ships descriptors for these programs:
* SU: `sugain`, `sufilter`, `sumute`, `sunmo`, `sufxdecon`, `sudipfilt`, `suradon`,
  `sushw`, `sustack`
* Madagascar: `sfbandpass`, `sffxdecon`, `sfmutter`, `sfagc`, `sfradon` (a transform)

`radon_demult` is a native module built on the same pipes: per gather it runs
Madagascar's `sfradon` forward, masks the model at `cut=` (cosine taper centered
on it, complementary weights for `keep=multiples` and `keep=primaries`) and runs
the inverse back to the gather's own offsets, read from the `offset` attribute
through an offset file, so gathers need not be regular. Parabolic Radon expects
NMO-corrected gathers; the run log gives each gather's model energy on both sides
of the cut. Most of the time is `sfradon`'s high-resolution inversion (about 2.5 s
per 57-trace gather; `inversion=ls` is about 18 times faster): `workers=N` runs N
gathers at once, with the same output and log (gather-mode adapters take it too;
docs/ADAPTERS.md, *Parallel gathers*).

```
radon_demult type=parabolic x0=3000 qmin=-100 qmax=500 nq=121 cut=60 taper=20 out=MULT
traces compute name=PRIM expr=TRACE-MULT
```

The traces travel through pipes.
* SU programs get SU traces, with headers converted back from wiz units. Only
  the headers a program is declared to write are read back.
* Madagascar programs get each gather as an RSF stream. Axis 2 is the trace
  index, or a regular attribute such as offset.
* Every trace's `wiz_id` travels along and is checked on the way back, so a
  program that drops or reorders traces is caught.
* A program that fails stops the run, and the error shows its command line and
  the end of its stderr. The run log records every command line, and the summary
  shows how many processes each step started and the time spent in them.

**Units: ms, as everywhere in wiz.** Parameters that SU or Madagascar take in
seconds (`tnmo`, `tmute`, `wagc`, `tp`, ...) are given in milliseconds, and wiz
converts them on the command line (`sunmo tnmo=0,600` runs `sunmo tnmo=0,0.6`).
Frequencies are in Hz, distances in m, velocities in m/s. `wiz modules NAME`
shows each parameter's units.

**Vectors: `vector=` and `out=`.** Every adapter works on one vector: `vector=`
(default `TRACE`). Its result replaces that vector, or goes to a new one with
`out=NAME`.
* With a 1:1 program (every trace comes back), the other vectors pass through
  unchanged.
* A reducing program such as `sustack` runs every vector, so they all stay
  aligned, and `out=` cannot be used. Its attributes come from the program's SU
  output headers; attributes that are not SU fields are dropped, with a warning.
* A transform such as `sfradon` (`adj=y` forward to p or q, `adj=n` back) also
  runs every vector. Forward, gathers become p/q traces keeping the gather key and
  `keep=` attributes, with fresh `wiz_id`s; the inverse restores the original
  traces exactly (from the forward in the same flow, or `geometry=` a dataset in
  the original domain). docs/ADAPTERS.md, *Transforms*.

[examples/demultiple.job](examples/demultiple.job) combines srme, Madagascar and
SU in one flow.

**Adding a program.** Draft a descriptor from the program's self-doc, review it,
and put it where wiz looks:

```bash
wiz adapter draft-su sukill            # from sudoc / the SU self-doc
wiz adapter draft-rsf sfdip            # from Madagascar's Python self-doc (rsf.doc)
```

1. The draft (`sukill.yaml`) lists every parameter it found, with its type,
   default and guessed units. Each line from the self-doc is kept as a comment, and
   the guesses to check are marked `# TODO`.
2. Check each one against the self-doc and the source:
   * units, especially seconds, which become ms in wiz;
   * the mode: `stream` for trace-by-trace programs, `gather` for ones that work
     across traces;
   * the trace behavior (`1:1` or `reducing`);
   * the headers it writes (SU) or `axis2` (Madagascar).

   Delete what wiz cannot use, such as files and `dt`.
3. Remove `review: true`. Until then the draft is not registered, and `wiz
   modules --all` lists it as a draft.
4. Put the file in a directory on `$WIZ_ADAPTER_PATH` (searched before the
   built-in descriptors, so it can also override one). `wiz modules NAME` shows the
   result.

The descriptor format, the SU and RSF conventions and the built-in descriptors'
decisions are in [docs/ADAPTERS.md](docs/ADAPTERS.md).

## Writing a plugin

Other packages can add modules. Declare an entry point in the `wiz.modules` group
in the package's `pyproject.toml`:

```toml
[project.entry-points."wiz.modules"]
wiz-gain = "wiz_gain.modules"              # a Python module: importing it registers
# wiz-gain = "wiz_gain.modules:register"   # or a callable that registers when called
```

and register modules in it with `@register_module`:

```python
# wiz_gain/modules.py
import numpy as np
from wiz.runtime import Module, Param, register_module


@register_module
class Gain(Module):
    """Scale vectors by a gain, clipped to a range."""
    name = "gain"
    params = (
        Param("vectors", "vectors", default="TRACE", suffix=True,
              help="vectors to scale; NAME:abs scales the absolute value"),
        Param("gain", "float", required=True),
        Param("gain_clip", "floats", default=[0.5, 2.0], help="min,max gain"),
        Param("clip", "float", default=None, allow_none=True,
              help="clip samples to +-clip; none: no clipping"),
    )

    def process(self, g):
        lo, hi = self.values["gain_clip"]
        for ref in self.values["vectors"]:          # VectorRef: .name, .suffix
            x = np.abs(g.vectors[ref.name]) if ref.suffix == "abs" else g.vectors[ref.name]
            x = x * np.clip(self.values["gain"], lo, hi)
            if self.values["clip"] is not None:
                x = np.clip(x, -self.values["clip"], self.values["clip"])
            g.vectors[ref.name] = x.astype(np.float32)
        yield g
```

`self.warn(msg, param=...)` in `validate()` reports a warning located at that
parameter (shown by editors and by `wiz run --dry-run`). Attributes and vectors a
module adds are recorded as coming from it (`StreamInfo.origins`, shown on hover).

A module's `validate()` must check `self.static`: when it is true (editors run

`Flow.validate(static=True)` on every change), it must not read trace samples or
compare header values, e.g. between datasets. Reading `meta.json`, header schemas
and file layouts is fine. Give parameters `help=` and, where they have them,
`units=`: both appear in the module's descriptor (`wiz modules NAME`).

`wiz run` and `wiz modules` load the built-in modules and then every installed

plugin. Each module's source package shows up as a column in `wiz modules`
(`builtin` for wiz's own) and as `"source"` in its JSON description. A plugin that
fails to import (a missing dependency, a module name already taken) does not
break wiz. It is skipped with `wiz: warning: plugin 'wiz-gain' (...) failed to
load, skipped: <error>`, and any modules it registered before failing are removed.

Parameter types (`Param(name, type, ...)`):

| type | job-file value | converts to |
|------|----------------|-------------|
| `int`, `float`, `str`, `bool` | `3`, `0.5`, `text`, `true`/`false` (also `yes`/`no`, `y`/`n`, `on`/`off`, `1`/`0`) | the value |
| `ints`, `floats`, `strs` | `1,2,3`, `gain_clip=0.5,2`, `a,b` | a list |
| `keys` | `fldr,-offset` (attribute names; `-` = descending) | list of str |
| `expr` | `"1000*offset/1500"` | `wiz.expr.Expr` |
| `selector` | `range(tracf, 1, 120, 10)`; `list(fldr, 1, 5)` | list of selectors |
| `path` | relative to the job file's directory | `Path` |
| `vector`, `vectors` | `TRACE`, `TRACE,MODEL` (must exist in the stream) | str, list of str |

Options: `default`, `required`, `choices`, `actions` (limit to some actions),
`multiple=True` (the key may be repeated), `table="name"` (one row per line),
`allow_none=True` (`none` in a job file, `None` from Python, overriding the
default), and `suffix=True` for `vectors`, where items may be `NAME:suffix` (e.g.
`MODEL:hilbert`). The name before `:` is checked against the stream and the item
becomes a `VectorRef` with `.name` and `.suffix`. Parameters without `suffix=True`
refuse suffixes.
