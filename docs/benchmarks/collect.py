"""Takes the times of a check in Nuke and writes them into benchmarks.json: collect.py TIMES.json COMMIT "DATE" [--final] [--slow SLOW_TIMES.json]

TIMES.json is what the Nuke check writes for a build. Every time in it comes from the Performance Benchmark plugin inside Nuke.
The average leaves out the first frame, which also loads files and prepares the graphics card. A setup with one frame keeps that one."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; DATA = HERE / "benchmarks.json"
times, commit, date = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], sys.argv[3]
d = json.loads(DATA.read_text()); d["setups"]["commit"], d["setups"]["date"] = commit, date
if "--final" in sys.argv: d["provisional"] = False
slow = []
if "--slow" in sys.argv: times.update(json.loads(Path(sys.argv[sys.argv.index("--slow") + 1]).read_text())); slow = d["setups"]["slowest"]; d["setups"].pop("slowest_source", None)
for r in d["setups"]["rows"] + d["setups"]["big"] + slow:
    for dev in ("GPU", "CPU"):
        t = times.get(f"{r['case']}, {dev}")
        if not t: sys.exit(f"{r['case']}, {dev} is missing")
        if t["error"]: sys.exit(f"{r['case']}, {dev} ended in an error")
        s = [f["s"] for f in t["frames"]]; use = s[1:] or s; r[dev.lower()] = round(sum(use) / len(use), 3); r[dev.lower() + "_frames"] = len(use)
DATA.write_text(json.dumps(d, indent=1) + "\n"); print("written", DATA)
for r in d["setups"]["rows"] + d["setups"]["big"] + slow: print(f"{r['name']:48} GPU {r['gpu']:7.3f}  CPU {r['cpu']:7.3f}")
