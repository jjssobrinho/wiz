import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702
import fakesu

a = fakesu.args()
key, value = a.get("key", "cdp"), int(a["value"])
for hdr, data in fakesu.traces():
    fakesu.put(hdr, key, value)
    fakesu.put(hdr, "tracf", 9999)        # an undeclared change wiz must ignore
    fakesu.write(hdr, data)
