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
| `history`     | list of `{"time", "op", ...}` entries appended by tools and jobs |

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
  never edited or deleted by users and is used to re-join attributes after
  external programs (SU, Madagascar) process the traces.

## Order and sorting

Disk order is write order. Sorting is done by computing a permutation from header
columns; data is only physically reordered when a job writes a new dataset.
`sorted_by` records the order a dataset was written in; the first key defines
gather boundaries when the dataset is read without an explicit sort.

## Writes

* New datasets are built in a hidden temporary directory and renamed into place.
* Attribute columns are written to a temp file and renamed; `meta.json` is
  replaced atomically. Adding or deleting an attribute never rewrites traces.

## SU interchange

* `ns` and `dt` must be uniform; they become `nt` and `dt` (µs → ms).
* SU header fields that are zero on every trace are not stored, except the core
  set: tracl tracr fldr tracf ep cdp cdpt trid offset sx sy gx gy gelev selev
  scalel scalco delrt.
* Export writes 0 for absent SU fields and drops non-SU attributes (with a warning).
* SU → wiz → SU is byte-identical, in either byte order.
