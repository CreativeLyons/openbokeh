"""Takes the focus pull of openBokeh, ZDefocus and Bokeh and writes it into benchmarks.json: collect_pull.py GPU.json CPU.json COMMIT "DATE"

Both files come from the Performance Benchmark plugin: {node: {"frames": [{"frame", "s"}]}}. Bokeh has no GPU mode and is read from whichever file holds it.
A pull that was only measured in part (openBokeh again on a new build) keeps the other nodes as they are."""
import json, sys
from pathlib import Path
DATA = Path(__file__).resolve().parent / "benchmarks.json"; gpu, cpu = (json.loads(Path(p).read_text()) for p in sys.argv[1:3]); d = json.loads(DATA.read_text()); p = d["pull"]
for r in p["rows"]:
    for dev, t in (("gpu", gpu), ("cpu", cpu)):
        n = t.get(r["node"]) or (cpu.get(r["node"]) or gpu.get(r["node"]) if dev == "cpu" else None)
        if r["node"] == "Bokeh" and dev == "gpu" or not n: continue
        s = [f["s"] for f in n["frames"]]
        if len(s) != p["frames"] or n["error"]: sys.exit(f"{r['node']}, {dev}: {len(s)} frames, error {n['error']}")
        r[dev] = round(sum(s) / len(s), 3); r["commit"], r["date"] = (sys.argv[3] if r["node"] == "openBokeh" else None), sys.argv[4]
DATA.write_text(json.dumps(d, indent=1) + "\n"); [print(r) for r in p["rows"]]
