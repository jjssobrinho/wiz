# wiz format specification, v0.1

## Dataset layout

A wiz dataset is a directory, conventionally named `*.wiz`:

```
name.wiz/
  meta.json        dataset description and attribute schema
  traces.f32       samples: little-endian float32, shape (ntr, nt), row-major
  headers/         one file per attribute: <name>.<type>, little-endian, length ntr
```

## meta.json

| key           | meaning |
|---------------|---------|
| `wiz_version` | format version (`"0.1"`); readers accept any 0.x |
| `ntr`         | number of traces |
| `nt`          | samples per trace, fixed for the whole dataset |
| `dt`          | sample interval in **ms** (float) |
| `t0`          | time of first sample in ms, or `null` when it varies per trace (then the `delrt` attribute is authoritative) |
| `sorted_by`   | list of keys describing the stored trace order (`"-key"` = descending), or `null` if unknown |
| `attributes`  | `{name: {"type", "units"?, "created_by"?, "hidden"?}}` |
| `history`     | list of `{"time", "op", ...}` entries appended by tools and jobs (see below) |

## Attributes

Types: `i32`, `i64`, `f32`, `f64`. Names must be valid identifiers.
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
* Attribute columns are written to a temp file and renamed; `meta.json` is
  replaced atomically. Adding, deleting or renaming an attribute never rewrites
  traces. New columns may be written in chunks; the column is only renamed into
  place once all `ntr` values are written.
* Renaming hard-links the column file under the new name, replaces `meta.json`,
  then removes the old name, so `meta.json` never refers to a missing file. (On
  file systems without hard links the file is renamed before `meta.json` is replaced.)
* Readers ignore files in `headers/` that `meta.json` does not list (e.g. orphans
  left by an interrupted operation); writers may overwrite them.

## History entries

Every entry has `time` (ISO 8601, local) and `op`. Entries written so far:

| `op`       | extra keys | written by |
|------------|------------|------------|
| `su2wiz`   | `source` (absolute SU path), `endian` (`little`/`big`) | `wiz su2wiz` |
| `wiz run`  | `job` (absolute job path, or `null` for flows built in Python), `flow` (every module of the flow, written back in job syntax with defaults), `step` (1-based position of the `out` that wrote the dataset) | `out` |
| `wiz attr` | `command` (the attributes action in job syntax) | `wiz attr` |

Tools must accept unknown `op` values and extra keys.

## SU interchange

* `ns` and `dt` must be uniform; they become `nt` and `dt` (µs → ms).
* SU header fields that are zero on every trace are not stored, except the core
  set: tracl tracr fldr tracf ep cdp cdpt trid offset sx sy gx gy gelev selev
  scalel scalco delrt.
* Export writes 0 for absent SU fields and drops non-SU attributes (with a warning).
* SU → wiz → SU is byte-identical, in either byte order.
