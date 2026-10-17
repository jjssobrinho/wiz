# wiz format specification, v0.2

## Versioning

`wiz_version` in `meta.json` is the version of this **format**, not of the wiz
package. The two are numbered independently:

* The format version changes only when the on-disk layout or the `meta.json`
  schema changes (files, their encoding, keys and their meaning). New modules,
  commands, history `op` values or other software changes do not change it.
* The package version (`pyproject.toml`, `wiz.__version__`, docs/CHANGELOG.md)
  changes with every release; each release notes which format versions it writes
  and reads.

| package | writes format | reads formats |
|---------|---------------|---------------|
| 0.1.0, 0.2.0 | 0.1 | 0.x |
| 0.3.0, 0.4.0 | 0.2 | 0.1 (read-only), 0.2 |

## Dataset layout

A wiz dataset is a directory, conventionally named `*.wiz`:

```
name.wiz/
  meta.json        dataset description, vector and attribute schema
  vectors/         one file per vector: <NAME>.f32, little-endian float32,
                   shape (ntr, nt), row-major
  headers/         one file per attribute: <name>.<type>, little-endian, length ntr
```

A dataset holds one or more **vectors**: named sample arrays that all share `ntr`,
`nt`, `dt` and the same attribute columns (e.g. raw and filtered samples of the
same traces). The default vector is `TRACE`; it is not mandatory, but a dataset
must have at least one vector.

## meta.json

| key           | meaning |
|---------------|---------|
| `wiz_version` | format version: `"0.2"`. Readers accept `"0.2"` and `"0.1"` (see *Format 0.1*) and refuse anything else |
| `ntr`         | number of traces |
| `nt`          | samples per trace, fixed for the whole dataset |
| `dt`          | sample interval in **ms** (float) |
| `t0`          | time of first sample in ms, or `null` when it varies per trace (then the `delrt` attribute is authoritative) |
| `vectors`     | `{NAME: {"type": "f32"}}`, at least one entry. Only `f32` exists so far; the per-vector dict leaves room for per-vector properties (e.g. its own `nt`) later |
| `sorted_by`   | list of keys describing the stored trace order (`"-key"` = descending), or `null` if unknown |
| `attributes`  | `{name: {"type", "units"?, "created_by"?, "hidden"?}}` |
| `history`     | list of `{"time", "op", ...}` entries appended by tools and jobs (see below) |

## Names

* **Vector** names match `^[A-Z][A-Z0-9_]*$` (`TRACE`, `RAW`, `PICK_2`).
* **Attribute** names are identifiers containing at least one lower-case letter
  (`offset`, `wb_twt`, `wiz_id`, `sX`).

The two sets can never overlap, so a future expression can refer to both
without ambiguity. Writers and editing tools enforce both rules.

## Attributes

Types: `i32`, `i64`, `f32`, `f64`. Names follow the rule above.
Names that match an SU header keyword have that keyword's meaning.

Conventions:

* **Time** is in milliseconds everywhere (`dt`, `t0`, and time-valued attributes
  such as `delrt`, `muts`, `mute`, `wb_twt`). Time attributes are `f32`, `units: "ms"`.
* **Coordinates and elevations** are stored in physical units (`f64`): SEG-Y/SU
  scalars (`scalco`, `scalel`) are applied on import and re-applied on export.
  The scalar columns are kept so export can reproduce the original integers.
* **`wiz_id`** (`i64`, hidden) is a per-trace identity assigned at import. It is
  never edited, renamed or deleted by users and is used to re-join attributes after
  external programs (SU, Madagascar) process the traces. Imported SU traces get
  their 0-based position in the SU file, whether converted with `su2wiz` or read
  directly by a job. Jobs carry `wiz_id` through every module and `out` writes it
  unchanged, so subsets and re-sorted copies keep the identity of their source traces.
  Traces made by a transform (e.g. Radon p traces) are new: they get fresh ids,
  unique within the job (above every id of its input); the inverse transform gives
  the original traces back with their original ids.
* **`created_by`** (optional) names the tool that computed an attribute, e.g.
  `"attributes add"` or `"qcamp"`.

## Order and sorting

Disk order is write order. Sorting is done by computing a permutation from header
columns; data is only physically reordered when a job writes a new dataset.
`sorted_by` records the order a dataset was written in; the first key defines
gather boundaries when the dataset is read without an explicit sort. Sorts are
stable, so traces with equal keys keep their previous relative order.

Jobs write the order of the stream they received. When an attribute named in the
order is deleted, dropped or recomputed, only the keys before it are kept (the
leading part of an order stays true); renaming an attribute renames it in
`sorted_by`, keeping a `-` prefix. The low-level `Dataset.delete_attribute()` is
more conservative and clears `sorted_by` entirely.

## Writes

* New datasets are built in a hidden temporary directory and renamed into place.
* Vector files and attribute columns are written to a temp file and renamed;
  `meta.json` is replaced atomically. Adding, deleting or renaming an attribute never rewrites
  traces. New columns may be written in chunks; the column is only renamed into
  place once all `ntr` values are written.
* Deleting a vector or attribute replaces `meta.json` first, then removes the
  file. The last vector cannot be deleted.
* Renaming (vectors and attributes) hard-links the file under the new name,
  replaces `meta.json`, then removes the old name, so `meta.json` never refers to
  a missing file. (On file systems without hard links the file is renamed before
  `meta.json` is replaced.)
* Readers ignore files in `vectors/` and `headers/` that `meta.json` does not list
  (e.g. orphans left by an interrupted operation); writers may overwrite them.

## Format 0.1

Format 0.1 (written by wiz 0.1.0 and 0.2.0) had a single `traces.f32` file at the
top level instead of `vectors/`, and no `vectors` key. Readers open 0.1 datasets
**read-only**, exposing `traces.f32` as the vector `TRACE`; they never rewrite
them. `wiz upgrade` migrates a 0.1 dataset in place:

1. check that every attribute name satisfies the 0.2 rule (otherwise refuse);
2. hard-link (or copy) `traces.f32` to `vectors/TRACE.f32`;
3. atomically replace `meta.json` with `wiz_version: "0.2"`, a `vectors` entry and
   a `wiz upgrade` history entry — before this step the directory is still a valid
   0.1 dataset, after it a valid 0.2 one;
4. remove `traces.f32` (a leftover from an interrupted upgrade is ignored and
   removed by the next `wiz upgrade`).

## History entries

Every entry has `time` (ISO 8601, local) and `op`. Entries written so far:

| `op`       | extra keys | written by |
|------------|------------|------------|
| `su2wiz`   | `source` (absolute SU path), `endian` (`little`/`big`) | `wiz su2wiz` |
| `wiz run`  | `job` (absolute job path, or `null` for flows built in Python), `log` (absolute path of the run log, e.g. `demo.log` next to `demo.job`, or `null` when the flow ran without one), `flow` (every module of the flow, written back in job syntax with defaults), `step` (1-based position of the `out` that wrote the dataset) | `out` |
| `wiz attr` | `command` (the attributes action in job syntax) | `wiz attr` |
| `wiz upgrade` | `from` (the previous format version) | `wiz upgrade` |
| `wiz expire` | `expires` (see *Expiry*) | `wiz expire` |

A `wiz run` entry also has `expires` when the `out` that wrote the dataset had
`expire_days=`.

Tools must accept unknown `op` values and extra keys.

### Expiry

A dataset can be tagged to be deleted after a date. Its expiry is the `expires`
value of the **last** history entry that has an `expires` key: an ISO 8601 local
time, or `null` for "never" (which cancels an earlier one). A dataset with no such
entry never expires. Readers ignore the tag; only `wiz clean --delete` acts on it,
by renaming an expired dataset to a hidden temporary name and then removing it.

## SU interchange

* SU files carry one sample array: import writes it to one vector (`TRACE` unless
  another name is given) and export writes one vector, ignoring the others.

* `ns` and `dt` must be uniform; they become `nt` and `dt` (µs → ms).
* SU header fields that are zero on every trace are not stored, except the core
  set: tracl tracr fldr tracf ep cdp cdpt trid offset sx sy gx gy gelev selev
  scalel scalco delrt.
* Export writes 0 for absent SU fields and drops non-SU attributes (with a warning).
* SU → wiz → SU is byte-identical, in either byte order.
