import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702
import fakesu

# one output trace per run of equal cdp: the sum, with the first trace's header
first = acc = None
for hdr, data in fakesu.traces():
    if first is not None and fakesu.get(hdr, "cdp") != fakesu.get(first, "cdp"):
        fakesu.write(first, acc)
        first = None
    if first is None:
        first, acc = hdr, data.copy()
    else:
        acc += data
if first is not None:
    fakesu.write(first, acc)
