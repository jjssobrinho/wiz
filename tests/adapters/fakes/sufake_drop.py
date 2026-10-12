import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702
import fakesu

n = int(fakesu.args().get("n", 1))
for i, (hdr, data) in enumerate(fakesu.traces()):
    if i != n:
        fakesu.write(hdr, data)
