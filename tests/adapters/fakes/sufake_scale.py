import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702
import fakesu

a = fakesu.args()
fakesu.log_argv()
factor = float(a.get("factor", 1))
for hdr, data in fakesu.traces():          # trace by trace, flushing each one
    fakesu.write(hdr, data * factor, flush=True)
