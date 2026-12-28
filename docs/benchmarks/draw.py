"""Draws the benchmark charts from benchmarks.json: python3 docs/benchmarks/draw.py

One command, no arguments. Writes pull.png, macbook.png, setups.png and quality.png beside this file and the tables here and in the README.md at the top of the repo.
Needs Pillow. On this Mac the python of Blender works too, it finds the Pillow that comes with RenderMan."""
import math, json, re, sys
from pathlib import Path
sys.path.append("/Applications/Pixar/RenderManProServer-28.0/lib/python3.13/site-packages-mpl")
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).resolve().parent; D = json.loads((HERE / "benchmarks.json").read_text())
BACK, INK, DIM, LINE, GPU, CPU, OWN, REST = "#1b1b1b", "#f2f2f2", "#b4b4b4", "#3a3a3a", "#d96f1e", "#4a8fe8", "#d96f1e", "#8a8a8a"
W, LEFT, BAR = 1600, 60, 34
def font(size, bold=False): return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=1 if bold else 0)
def one(v): return f"{v + 1e-6:.1f}"      # dB with one digit, half goes up: 41.05 is 41.1, as in difference.jpg
def sec(v): return f"{v:.2f} s" if v < 10 else f"{v:.1f} s"
FIRST = " (provisional)" if D["provisional"] else ""


def chart(name, title, note, groups, legend, foot, room, unit=sec, start=0, extra=None):
    """groups: (label, [(value, colour)]) from top to bottom. Bars share one scale from `start`; `room` is the width kept for the labels."""
    big = max(v for _, bars in groups for v, _ in bars); x0 = LEFT + room; wide = W - x0 - 350
    h = 210 + (56 if legend else 0) + sum(len(b) * (BAR + 4) + 30 for _, b in groups) + 40 + 38 * len(foot); im = Image.new("RGB", (W, h), BACK); q = ImageDraw.Draw(im)
    q.text((LEFT, 44), title + FIRST, INK, font(46, True)); q.text((LEFT, 108), note, DIM, font(30)); y = 176
    if legend:
        x = LEFT
        for t, c in legend: q.rounded_rectangle((x, y + 4, x + 26, y + 30), 4, fill=c); q.text((x + 38, y), t, INK, font(28)); x += 70 + q.textlength(t, font(28))
        y += 56
    top = y
    for label, bars in groups:
        tall = len(bars) * (BAR + 4) - 4
        if start: q.line((x0, y + tall / 2, x0 + wide * (bars[0][0] - start) / (big - start), y + tall / 2), fill=LINE, width=2)      # a scale without a zero: dots, not bars
        q.text((x0 - 24, y + tall / 2), label, INK, font(29, True), anchor="rm")
        for k, (v, c) in enumerate(bars):
            a = y + k * (BAR + 4); x = x0 + max(5, wide * (v - start) / (big - start)); (q.ellipse((x - 11, a + BAR / 2 - 11, x + 11, a + BAR / 2 + 11), fill=c) if start else q.rounded_rectangle((x0, a, x, a + BAR), 4, fill=c, corners=(False, True, True, False))); t = unit(v); q.text((x + 14 + (8 if start else 0), a + BAR / 2), t, INK, font(29, True), anchor="lm")
            more = extra(label, k, v) if extra else ""
            if more: q.text((x + 28 + q.textlength(t, font(29, True)), a + BAR / 2), more, DIM, font(26), anchor="lm")
        y += tall + 34
    q.line((x0, top - 8, x0, y - 26), fill=LINE, width=2)
    for t in foot: q.text((LEFT, y + 4), t, DIM, font(26)); y += 38
    im.crop((0, 0, W, int(y + 40))).save(HERE / name, optimize=True); print(name, (W, int(y + 40)))


def tools(key, name, foot):
    p = D[key]; best = {d: next(r[d] for r in p["rows"] if r["node"] == "openBokeh") for d in ("gpu", "cpu")}
    groups = [(r["label"], [(r[d], c) for d, c in (("gpu", GPU), ("cpu", CPU)) if r.get(d)]) for r in p["rows"]]
    def times(label, k, v):
        r = next(r for r in p["rows"] if r["label"] == label); d = [d for d in ("gpu", "cpu") if r.get(d)][k]
        return "" if r["node"] == "openBokeh" else f"{v / best[d]:.1f}x the time"
    chart(name, p["title"], p["note"], groups, [("GPU", GPU), ("CPU", CPU)], foot, 430, extra=times)


def table(rows): return "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])] + ["| " + " | ".join(r) + " |" for r in rows[1:]])
def fill(text, name, body): return re.sub(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", lambda m: m[1] + body + "\n" + m[2], text, flags=re.S)


def off(db): return 100 * 10 ** (-db / 20)      # the root mean square difference in percent of white: display values from 0 to 1
same = "Timed with the Performance Benchmark plugin inside Nuke."
tools("pull", "pull.png", [D["computer"], same]); tools("macbook", "macbook.png", [D["macbook"]["computer"], same])
s = D["setups"]; chart("setups.png", s["title"], s["note"], [(r["name"], [(r["gpu"], GPU), (r["cpu"], CPU)]) for r in s["rows"]], [("GPU", GPU), ("CPU", CPU)], [D["computer"], same + " The first frame of each run is left out."], 560)
g = D["quality"]; chart("quality.png", g["title"], g["note"], [(r["name"], [(r["whole"], OWN if r["name"].startswith("openBokeh") else REST)]) for r in g["rows"]], None, ["The scale runs from 30 dB. Measured outside Nuke on the rendered images."], 560, unit=lambda v: one(v) + " dB", start=30, extra=lambda label, k, v: f"{off(v):.1f}% error")
def clock(v): v = round(v); return f"{v} s" if v < 60 else f"{v // 60} min {v % 60:02d} s"
o, z, b = D["pull"]["rows"]; n = D["pull"]["frames"]
headline = f"A {n}-frame HD rack focus with deep input takes openBokeh {clock(o['gpu'] * n)} on the GPU or {clock(o['cpu'] * n)} on the CPU. ZDefocus takes {clock(z['gpu'] * n)} on the GPU, and Foundry's Bokeh {clock(b['cpu'] * n)} on the CPU."
def long(v): return f"{v:.0f} s" if v < 60 else f"{round(v) // 60} min {round(v) % 60} s"
def slowest(r): return f"{long(r['gpu'])} on the GPU" + (f" and {long(r['cpu'])} on the CPU" if "cpu" in r else "") + f" {r['name']}"
slow = "An HD frame of the clock scene with deep input takes about " + ", and about ".join(slowest(r) for r in s["slowest"]) + "."
d = D["devices"]["rows"]; top = max(r["most"] for r in d) / 2.55; far = max(r["largest"] for r in d) / 2.55; devices = f"In {len(d)} frames of the rack focus, compared as displayed in sRGB, 99.9% of the pixels match within {math.ceil(top * 10) / 10:.1f}% of the 0-1 display range. The largest difference in a single pixel is {far:.1f}%."
q = {r["name"]: r["whole"] for r in g["rows"]}; ours, zd, bk = q["openBokeh, front depth"], q["ZDefocus, front depth"], q["Bokeh, deep input"]
db = f"{one(ours)} dB is a typical error of {off(ours):.1f}% of white, and {one(bk)} dB is {off(bk):.1f}%. In this frame Bokeh with deep input is about {off(bk) / off(ours):.1f} times as far from RenderMan as openBokeh, and ZDefocus with front depth about {off(zd) / off(ours):.1f} times."
short = "**These numbers are provisional and will be measured again on the final 0.1.0 build.**" if D["provisional"] else ""
for f in (HERE / "README.md", HERE.parents[1] / "README.md"):
    t = f.read_text(); a = lambda r, d: sec(r[d]) if r.get(d) else "CPU only"
    for k in ("pull", "macbook"): t = fill(t, k, table([["Node", "GPU, per frame", "CPU, per frame"]] + [[r["label"], a(r, "gpu"), a(r, "cpu")] for r in D[k]["rows"]]))
    t = fill(t, "setups", table([["Setup", "GPU, per frame", "CPU, per frame"]] + [[r["name"], sec(r["gpu"]), sec(r["cpu"])] for r in s["rows"] + s["big"]]))
    t = fill(t, "quality", table([["Node and depth", "Whole frame", "Without windows", "Edges", "Front edges", "Windows"]] + [[r["name"]] + [one(r[k]) for k in ("whole", "no windows", "edges", "front edges", "windows")] for r in g["rows"]]))
    t = fill(t, "state", ("**Provisional: these numbers will be measured again on the final 0.1.0 build.** " if D["provisional"] else "") + f"openBokeh, {s['date']}. The rack focus: {o['date']}. ZDefocus and Bokeh were measured on {D['pull']['rows'][1]['date']} and not again, because their nodes have not changed. The laptop: {D['macbook']['rows'][0]['date']}.")
    for k, line in (("headline", headline), ("slow", slow), ("devices", devices), ("db", db)): t = re.sub(rf"(<!-- {k} -->).*?(<!-- /{k} -->)", lambda m: m[1] + line + m[2], t)
    t = fill(t, "apart", table([["Frame", "99.9% of pixels are within", "Largest difference", "Pixels off by more than 1"]] + [[str(r["frame"]), f"{r['most']:.2f}", f"{r['largest']:.1f}", f"{r['over_1']} of {D['devices']['pixels']:,}"] for r in d]))
    t = fill(t, "short", short); f.write_text(t); print("tables in", f)
