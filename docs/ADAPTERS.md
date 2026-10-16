# External-program adapters

An adapter runs an SU or Madagascar program as a flow module. Each program is
described by one YAML file (schema: [adapter.schema.json](adapter.schema.json)).
The descriptor's parameters become ordinary module parameters, so job files, `wiz
modules`, `wiz run --dry-run` and editors treat adapters like built-in modules.

## Where descriptors come from

* every directory in `$WIZ_ADAPTER_PATH` (separated by `:`), searched first
* the built-in `src/wiz/adapters/su/*.yaml` and `src/wiz/adapters/rsf/*.yaml` (Madagascar)

The first descriptor of a program wins, so a local descriptor overrides a built-in
one. A draft (`review: true`) never registers and never shadows another descriptor.

A program's module is registered only if its executable is found: on `PATH`, then
in `$CWPROOT/bin` (SU) or `$RSFROOT/bin` (Madagascar). `wiz modules --all` also
lists the adapters that are not available, with the reason. A descriptor that is
invalid is skipped with a warning and listed there too.

## Built-in SU adapters

| module | mode, behavior | notes |
|--------|----------------|-------|
| `sugain` | stream, 1:1 | `wagc` in ms; `panel=true` gains every trace of the run |
| `sufilter` | stream, 1:1 | `f` in Hz |
| `sumute` | stream, 1:1 | `tmute`, `tm0`, `twindow` in ms; writes `muts` and `mute` |
| `sunmo` | stream, 1:1 | `tnmo` in ms; one `tnmo`/`vnmo` row per cdp (see *Tables*) |
| `sufxdecon` | gather, 1:1 | `taper`, `twlen` in ms |
| `sudipfilt` | gather, 1:1 | `slopes`, `bias` in ms per `dx` unit |
| `suradon` | gather, 1:1 | `choose=1/2/3` only (0 and 4 change the traces: refused, see `radon_demult`); `pmin`, `pmax`, `dp`, `pmula`, `pmulb`, `lagc` in ms; `cdpkey`/`nxmax` follow the gathers (*Ensembles*); its `ninterp` defaults to 1 in the source, not 0 |
| `sushw` | stream, 1:1 | `key` may list several headers; writes them |
| `sustack` | stream, reducing | writes `nhs`, `tracl`, `offset` (0 unless key=offset) |
| `sustolt` | stream, 1:1 | `tmig` in ms, `dxcdp` in m; stacked data or NMO-corrected common-offset gathers; drops traces outside `cdpmin`..`cdpmax` (the run then fails: select the range first) |

Each descriptor's header comment lists the parameters left out (temporary
directories, files of binary values, `dt`, sustack's `repeat`) and why. The
values were checked against `sudoc` and the SU source.

## Built-in Madagascar adapters

All run in gather mode: 1:1, except `sfradon`, a transform (see *Transforms*).

| module | axis 2 | notes |
|--------|--------|-------|
| `sfbandpass` | trace | `flo`, `fhi` in Hz |
| `sffxdecon` | trace | `taper`, `twlen` in ms; `n2w`, `lenf` in traces |
| `sfagc` | trace | `rect1` in samples, `rect2` in traces (`rect2>1` smooths across traces) |
| `sfradon` | transform | `adj=y` forward to `p` (s/km) or, with `parab=y`, `q` (ms at `x0`); `adj=n` back; `p0`, `dp` in the program's units (s, or s/m); offsets go in an offset file, so gathers need not be regular |
| `sfmutter` | offset (tolerance 0.5 m) | `tp`, `t0` in ms; `v0` in m/s (no default: Madagascar's 1.45 is km/s); `slope0`, `slopep` in ms per m; always run with `half=n` |

## Drafting a descriptor

```bash
wiz adapter draft-su sukill [-o sukill.yaml] [--force]
wiz adapter draft-rsf sfdip [-o sfdip.yaml] [--force]
```

`draft-rsf` reads Madagascar's Python self-documentation (`rsf.doc.progs`, under
`$RSFROOT/lib/python3*/site-packages`) in a separate Python process. It writes every
parameter with its type, default and range. Bools become true/false, an
enumerated range becomes `choices`, and `name#` becomes `name1` (time) and `name2`
(traces). Defaults that are expressions (e.g. `1./(2*dt)`) are left out, and file
parameters are commented out. Units are guessed from the descriptions and marked
`# TODO: confirm`:
* Hz for frequencies;
* s for times, tapers and window lengths;
* m/s for velocities, whose km/s defaults are dropped;
* s for slopes (ms per m in wiz);
* m for offsets and distances.

The draft uses `axis2: trace` with a TODO to use an attribute if the program reads o2/d2.

`draft-su` reads the program's self-doc, from `sudoc` or else from the program run with a
terminal as stdin. It writes a draft with every parameter it finds. Type, default,
units (`s`, `Hz`) and `kind: su_key` are guessed, the original self-doc line is a
comment above each parameter, and guesses to check are marked `# TODO`. The
headers come from the self-doc's "Trace header fields" lines. The draft carries
`review: true`, which keeps it unregistered (`wiz modules --all` lists it as a
draft) until someone has checked it and removed the flag.

## Descriptor

```yaml
program: sushw          # executable name, and the module name
package: su             # su | madagascar
help: Set a header word
mode: stream            # stream: one process for the whole flow; gather: one per gather
trace_behavior: "1:1"   # 1:1 (every trace back, in order) | reducing (SU only)
params:
  - {name: key, type: str, kind: su_key, default: cdp, help: header to set}
  - {name: a, type: float, help: value on the first trace}
  - {name: tmax, type: float, units: s, default: 2.0}
headers_read: []        # SU fields the program reads ($param: the value of a parameter)
headers_written: ["$key"]   # SU fields it writes: only these are read back
```

Parameter keys: `name`, `type` (`int float str bool ints floats strs`), `default`,
`required`, `choices` (for lists: each item), `units` (`s ms Hz m m/s none`), `help`,
`kind` (`plain`, or `su_key` for a `str`/`strs` parameter naming SU header keys;
its choices are the SU keys) and `table`. Top-level `review: true` marks a draft.
A `$param` in `headers_read`/`headers_written` names the header(s) a `str` or
`strs` parameter holds (`sushw key=fldr,ep` writes both).

* **`fixed_args`** (top level): `key=value` arguments always passed to the
  program and not exposed as parameters. For example, `sfmutter` gets `half=n`
  because wiz sends full offsets.
* **Tables.** Parameters with the same `table:` name are the columns of a table,
  given one row per line in a job file (the module line is the first row). On the
  command line they are written row by row, e.g. `sunmo`:

  ```
  sunmo cdp=100,200 tnmo=0,1000 vnmo=1500,2000
      tnmo=0,1200 vnmo=1600,2500
  ```
  runs `sunmo cdp=100,200 tnmo=0,1 vnmo=1500,2000 tnmo=0,1.2 vnmo=1600,2500`.

* **Refused values** (parameter key `refused`): values the program accepts but
  wiz rejects, each with its own message, checked before `choices`. `suradon`
  refuses `choose=0` and `choose=4`, whose output is not one trace per input trace:

  ```yaml
  - name: choose
    type: int
    choices: [1, 2, 3]
    refused: {0: "returns Radon-domain traces ...; use radon_demult ..."}
  ```
* **Ensembles** (top level, SU gather mode): `ensemble: {key: cdpkey, size: nxmax}`
  for programs that group traces themselves. `key` names an `su_key` parameter
  without a default: unset, it becomes the stream's gather key (which must be an
  integer SU field), so the program groups exactly like wiz; set to another key,
  validation fails. `size` names an `int` parameter without a default: unset, each
  gather's command gets its trace count; set, a larger gather fails with a message.
* **Units.** A parameter in seconds (`units: s`) is shown and given in **ms**, like
  every time in wiz: its default is converted and its help says ms. wiz converts
  it back to seconds on the program's command line, element by element for lists.
* **Command line.** `program key=value ...` with only the parameters set in the job;
  the others keep the program's own defaults. Lists are comma-separated, booleans
  `1`/`0` (SU) or `y`/`n` (Madagascar). The exact command line is written to the
  run log at debug level.

Every adapter also takes `vector=` (the vector sent to the program, default
`TRACE`) and `out=` (where the result goes; default: replace `vector`). Other
vectors pass through 1:1 programs unchanged.

## SU programs

Traces are sent as native little-endian SU, with headers converted as `wiz2su`
does (scalars re-applied, times from ms). `ns` and `dt` must be representable in
SU, and the program must return the same number of samples per trace.

* **wiz_id** travels in `unass0` (low 16 bits) and `unass1` (high 16 bits), so ids
  up to 2^31-1 are supported. A stream holding attributes of those names is
  rejected. For 1:1 programs, the returned ids must match those sent, count and
  order: otherwise the run fails, naming the program and the first mismatch.
* **Headers.** Only `headers_written` fields are read back, converted to wiz units
  with the returned scalars. Every other attribute keeps its value. Writing a sort
  key ends the known order at that key; writing the primary key ends the gathers.
* **stream mode** starts one process for the whole flow. A writer thread feeds it
  and a reader thread parses its output, so programs that read everything before
  writing work too. Gathers are put back together from the returned traces.
* **gather mode** starts one process per gather.
* **reducing** programs (e.g. a stack): attributes come from the output SU headers.
  Attributes that are not SU fields are dropped (a warning lists them). `wiz_id`
  is the id of the input trace whose header the program kept. Every vector is run
  through its own process, so all vectors stay aligned, and `out=` cannot be used.
  In stream mode the output is regrouped on the primary key when it is kept.
* A non-zero exit fails the run with the program, its command line and the last
  20 lines of its stderr.

## Madagascar programs

These run in gather mode only and must keep the shape of their input. Each gather
is written to the program's stdin as an RSF stream: a header with `in="stdin"`,
then `\014\014\004`, then native float32. The output RSF stream is read from
stdout (checked against Madagascar 4.3). The axes are:

* axis 1: `n1=nt`, `d1=dt` and `o1=t0`, in seconds;
* axis 2: `axis2: trace` (index, `o2=0 d2=1`; the default), or
  `axis2: {attribute: offset, tolerance: 0.5}`. The attribute must be regular
  within the tolerance in every gather, otherwise the run fails, listing the
  irregular trace positions.

Headers are not sent; every attribute (and `wiz_id`) passes through unchanged.

## Transforms (`trace_behavior: transform`)

A transform maps each gather's n traces to m traces along another axis, with the
same number of samples, and back: `sfradon adj=y` (forward, offsets to p or q) and
`adj=n` (inverse). Every vector of the stream is transformed with the same
parameters, so they stay aligned; there is no `vector=`/`out=`. The flow checks
that a transform keeps the gather key and the `nt` its validation declares (the
same, unless `tpad=`).

```
sfradon adj=y parab=y x0=3000 np=141 p0=-0.1 dp=0.005 keep=wb_twt   # forward to q
mute side=above time=q-100 vectors=TRACE                            # work in q
sfradon adj=n parab=y x0=3000                                        # back to offsets
```

* **Forward.** The output gather keeps the gather key and the `keep=` attributes
  (asserted constant per gather; a varying one fails, naming the gather), and gets
  the axis attribute (`q` in ms, or `p` in s/km for `parab=n`), `tracf = 1..m` and
  fresh `wiz_id`s unique within the flow. Every other attribute is dropped and
  listed once in the log. The stream is sorted by the gather key, then the axis,
  so validation, the editor and `--dry-run` show the transformed stream.
* **Inverse.** The original traces come back exactly, every attribute and
  `wiz_id`, in their original order. Their geometry is taken from the forward in
  the same flow (stashed on each gather, carried by the flow through modules that
  rebuild gathers), or, for a transformed stream read from disk, from
  `geometry=<dataset in the original domain>`, by gather key. A gather missing from
  the geometry, or with another trace count than the forward saw, fails the run.
  `geometry=` may also name a dataset that an `out` earlier in the same flow
  writes: it exists only when the flow ends, so validation uses what that `out`
  writes and the run uses the forward's stash.
* **`tpad=`** (ms, forward, default 0: the program's own result). Zero time added
  on top of every trace before the program and kept: the transformed stream starts
  `tpad` earlier (negative `t0`; SU `delrt`) and is `tpad` longer. `sfradon` works
  on a padded FFT internally but writes tau from `t0` on, so model energy at
  negative tau is dropped. In linear tau-p tau is the time at zero offset
  (`tau = t - p x`): on shot gathers the direct wave has tau near 0 and far-offset
  reflections reach negative tau at large p, and without the pad the inverse shows
  a fan of lines from zero offset and time. `tpad=500` was enough on a 3 km
  marine spread (round-trip residual 8.4% to 4.3%). The inverse needs no
  parameter: it removes the pad found by comparing its stream's `nt`/`t0` with the
  original domain's (the forward's input, or `geometry=`). A mute or mask in the
  transformed domain must cover the padded part too.
* **Descriptor.**

  ```yaml
  trace_behavior: transform
  transform:
    direction: {param: adj, forward: true}       # bool parameter: true = forward
    positions: {param: offset, attribute: offset}  # file of positions passed as offset=
    count: nx                                    # filled by wiz for the inverse
    match: [parab, x0]                           # the inverse must repeat these
    axis:                                        # the first entry whose when: matches
      - {when: {parab: true}, attribute: q, units: ms, scale: 1000, n: np, o: p0, d: dp}
      - {when: {parab: false}, attribute: p, units: s/km, scale: 1000, divide_by: x0, n: np, o: p0, d: dp}
  ```

  The axis values are `scale * (o + d * i) / divide_by` for `i < n`, from the
  parameters (`divide_by` optional: `sfradon` linear p is in seconds per `x0`
  metres, so p in s/km is `1000 * p / x0`), checked against the program's output
  header; the inverse reads them back (they must be regular). The forward records
  the `match:` parameters (default: the `when:` ones and `divide_by`), and an
  inverse in the same flow with other values is refused. `positions.param` and `count` are filled by wiz and must not be
  declared parameters. Transforms are Madagascar programs in gather mode, and take
  `workers=` like every gather-mode adapter.

## Instrumentation

The run summary adds, for each adapter step, the number of processes started and
the total time spent inside them (summed over processes, so with `workers=` it can
exceed the step's elapsed time).

## Parallel gathers (`workers=`)

Every gather-mode adapter (SU `mode: gather` and every Madagascar program), and
`radon_demult`, takes `workers=N` (default 1; the name is reserved in
descriptors): up to N gathers run through their programs at once. Payloads, ids
and command lines are prepared in order in the main thread, only the program runs
happen on worker threads (the work is in the external processes), and results are
checked, logged and passed on in input order, so the output and the log are the
same as with one worker. At most 2 x N gathers are in flight. A failing gather
fails the run with its program's message; if the flow fails elsewhere, the
programs still running are killed.

```
radon_demult x0=3000 qmin=-100 qmax=600 nq=141 cut=60 out=MULT workers=10
```
