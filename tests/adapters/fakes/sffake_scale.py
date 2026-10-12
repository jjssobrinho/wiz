import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702
import json
import shlex

import numpy as np

import fakesu

SEP = b"\014\014\004"
factor = float(fakesu.args().get("factor", 1))
raw = sys.stdin.buffer.read()
pos = raw.index(SEP)
text = raw[:pos].decode()
hdr = dict(t.split("=", 1) for t in shlex.split(text) if "=" in t)
if os.environ.get("FAKE_RSF"):
    with open(os.environ["FAKE_RSF"], "a") as f:
        f.write(json.dumps(hdr) + "\n")
assert hdr["in"] == "stdin" and hdr["data_format"] == "native_float", hdr
n1, n2 = int(hdr["n1"]), int(hdr["n2"])
data = np.frombuffer(raw[pos + 3:], dtype="<f4")
assert data.size == n1 * n2, (data.size, n1, n2)
out = sys.stdout.buffer
# like Madagascar: input header, history line, in= lines, blank line, separator
out.write(text.encode() + b"\n4.3-git\tsffake_scale\tfake:\n\n\tin=\"stdout\"\n\tin=\"stdin\"\n\n")
out.write(SEP + (data * factor).astype("<f4").tobytes())
