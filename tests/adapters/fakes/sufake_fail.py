import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702

sys.stdin.buffer.read(100)
for i in range(30):
    print(f"fake error line {i}", file=sys.stderr)
sys.exit(3)
