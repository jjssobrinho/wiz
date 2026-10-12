# External-program adapters

An adapter runs an SU or Madagascar program as a flow module. Each program is
described by one YAML file (schema: [adapter.schema.json](adapter.schema.json)).
The descriptor's parameters become ordinary module parameters, so job files, `wiz
modules`, `wiz run --dry-run` and editors treat adapters like built-in modules.

## Where descriptors come from

* every directory in `$WIZ_ADAPTER_PATH` (separated by `:`), searched first
* the built-in `src/wiz/adapters/su/*.yaml` (and `madagascar/`, empty so far)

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
| `sushw` | stream, 1:1 | `key` may list several headers; writes them |
| `sustack` | stream, reducing | writes `nhs`, `tracl`, `offset` (0 unless key=offset) |

Each descriptor's header comment lists the parameters left out (temporary
directories, files of binary values, `dt`, sustack's `repeat`) and why. The
values were checked against `sudoc` and the SU source.

## Drafting a descriptor

```bash
wiz adapter draft-su sukill [-o sukill.yaml] [--force]
```

This reads the program's self-doc, from `sudoc` or else from the program run with a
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

* **Tables.** Parameters with the same `table:` name are the columns of a table,
  given one row per line in a job file (the module line is the first row). On the
  command line they are written row by row, e.g. `sunmo`:

  ```
  sunmo cdp=100,200 tnmo=0,1000 vnmo=1500,2000
      tnmo=0,1200 vnmo=1600,2500
  ```
  runs `sunmo cdp=100,200 tnmo=0,1 vnmo=1500,2000 tnmo=0,1.2 vnmo=1600,2500`.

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

## Instrumentation

The run summary adds, for each adapter step, the number of processes started and
the total time spent inside them.
