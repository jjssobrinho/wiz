import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702
import fakesu

factor = float(fakesu.args().get("factor", 1))
for hdr, data in fakesu.all_traces():      # reads all its input before writing
    fakesu.write(hdr, data * factor)
