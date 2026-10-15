import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702

# Echo the SU input after a pause: FAKE_SLEEP seconds, or FAKE_SLEEP_BY_CDP seconds
# times (last cdp digit) so later gathers can finish before earlier ones.
data = sys.stdin.buffer.read()
pause = float(os.environ.get("FAKE_SLEEP", "0"))
by_cdp = os.environ.get("FAKE_SLEEP_BY_CDP")
if by_cdp and len(data) >= 24:
    cdp = int.from_bytes(data[20:24], sys.byteorder, signed=True)
    pause = float(by_cdp) * (5 - cdp % 5)
time.sleep(pause)
sys.stdout.buffer.write(data)
