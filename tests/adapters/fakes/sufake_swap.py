import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702
import fakesu

tr = fakesu.all_traces()
n = int(fakesu.args().get("n", 1))
tr[n - 1], tr[n] = tr[n], tr[n - 1]
for hdr, data in tr:
    fakesu.write(hdr, data)
