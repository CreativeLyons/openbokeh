"""How far the GPU and the CPU are apart: gpu_against_cpu.py "GPU.%04d.exr" "CPU.%04d.exr" COMMIT [frame ...]

Compares finished frames that Nuke rendered, as they show on a screen (sRGB, 0 to 255), and writes the result into benchmarks.json."""
import json, sys
from pathlib import Path
import numpy as np, OpenImageIO as o
F = Path(__file__).with_name("benchmarks.json"); frames = [int(f) for f in sys.argv[4:]] or [0, 20, 40, 50, 60, 80, 100, 119]


def screen(p):
    a = np.asarray(o.ImageBuf(p).get_pixels(o.FLOAT))[..., :3]; a = np.clip(np.nan_to_num(a), 0, 1)
    return np.where(a <= .0031308, 12.92 * a, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - .055) * 255


rows = []
for f in frames:
    d = np.abs(screen(sys.argv[1] % f) - screen(sys.argv[2] % f)).max(2)
    rows.append({"frame": f, "most": round(float(np.percentile(d, 99.9)), 2), "largest": round(float(d.max()), 1), "over_1": int((d > 1).sum())}); print(rows[-1])
D = json.loads(F.read_text()); D["devices"] = {"commit": sys.argv[3], "pixels": int(d.size), "rows": rows}; F.write_text(json.dumps(D, indent=1) + "\n")
