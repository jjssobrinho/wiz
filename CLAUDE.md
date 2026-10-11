- Project: "wiz", a seismic processing framework built around the wiz trace format. Format spec is docs/SPEC.md; read it before changing anything in src/wiz/dataset.py or src/wiz/su.py.
- Environment: WSL/Linux, venv at ~/.venvs/wiz. Run tests with `python -m pytest`. A real-data round-trip test runs when WIZ_TEST_SU points to an SU file.
- Conventions: all times in milliseconds (float); attribute names reuse SU keywords where meanings match; coordinates/elevations stored in physical units (f64) with scalars applied; numeric attribute types only (i32, i64, f32, f64); hidden attribute wiz_id is managed by wiz and never written by user code; disk order is write order and sorting is done by permutation.
- Data in flows moves as gathers. A gather is a run of consecutive traces sharing the value of the primary sort key.
- Every new feature needs tests. Prefer small synthetic datasets built with wiz.DatasetWriter in tests. Never weaken the byte-identical SU round-trip test.
- Write atomically (temp + rename), as dataset.py already does.

Also add to pyproject.toml:
[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]