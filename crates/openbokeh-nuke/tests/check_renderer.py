"""Checks the node's renderer outside Nuke, through the same C interface that the Nuke side uses.

Usage: python check_renderer.py LIBRARY FOLDER
LIBRARY is a build made without NUKE_SOURCE_PATH. FOLDER holds color.exr, depth.exr and ref.exr of the
classroom shot (25 mm, f/0.25, focus 2.7 m, 32 mm aperture). Needs numpy and OpenEXR.
"""
import ctypes as C, sys, time
import numpy as np, OpenEXR

INTS = {"mode", "depth_math", "lens_model", "quality", "kernel", "output", "use_gpu", "threads", "blades", "axial_type", "lateral_own", "color_alphas", "alpha_channel"}
NAMES = """mode depth_math lens_model quality kernel output use_gpu threads unit_mm focal_length f_stop haperture focus focus_range
size max_size front_mult back_mult pixel_scale pixel_aspect format_w format_h center_x center_y blades blade_angle
blade_curvature ring aspect catseye axial axial_type spherical astigmatism lateral bloom bloom_size bloom_threshold
diffusion lateral_smooth lateral_swirl lateral_protect lateral_own lateral_red lateral_green lateral_blue lateral_x lateral_y color_alphas
barndoors barndoors_top barndoors_bottom barndoors_left barndoors_right light_loss alpha_channel field_curvature coma coma_wing coma_color""".split()


class Params(C.Structure):
    _fields_ = [(n, C.c_int32 if n in INTS else C.c_float) for n in NAMES]


class Behind(C.Structure):
    """OpenBokehBehind of cpp/openbokeh.h, from arrays with one value, or one colour, for each split pixel."""
    _fields_ = [(n, C.c_void_p) for n in ("pixel", "depth", "front_coverage", "color")] + [("count", C.c_size_t)]

    def __init__(self, pixel, depth, front_coverage, color):
        self.keep = [np.ascontiguousarray(pixel, np.uint32), *(np.ascontiguousarray(a, np.float32) for a in (depth, front_coverage, color))]
        super().__init__(*(a.ctypes.data for a in self.keep), len(self.keep[0]))


class Picture(C.Structure):
    """OpenBokehPicture of cpp/openbokeh.h."""
    _fields_ = [("image", C.c_void_p), ("depth", C.c_void_p), ("behind", C.POINTER(Behind))]


lib = C.CDLL(sys.argv[1]); folder = sys.argv[2]
Abort = C.CFUNCTYPE(C.c_bool, C.c_void_p)


def read(name):
    ch = OpenEXR.File(f"{folder}/{name}.exr").parts[0].channels
    key = next(k for k in ("RGBA", "RGB", *ch) if k in ch)
    px = ch[key].pixels
    return np.ascontiguousarray(px if px.ndim == 3 else px[..., None], dtype=np.float32)


color, ref = read("color"), read("ref")[..., :3]
depth = read("depth")[..., 0].copy()
H, W = depth.shape
if color.shape[2] == 3:
    color = np.concatenate([color, np.ones((H, W, 1), np.float32)], 2)
BASE = dict(use_gpu=1, quality=1, lens_model=1, unit_mm=1000, focal_length=25, f_stop=.25, haperture=32, focus=2.7, size=20, max_size=W * .056,
            front_mult=1, back_mult=1, pixel_scale=1, pixel_aspect=1, format_w=W, format_h=H, center_x=W / 2,
            center_y=H / 2, blades=6, blade_curvature=.5, aspect=1, bloom_size=.05, bloom_threshold=1)


def render(region=None, full=None, channels=4, z=depth, abort=None, kernel_image=None, source=None, behind=None, **changes):
    p = Params(**{**BASE, **changes}); err = C.create_string_buffer(512)
    x0, y0, x1, y1 = full or (0, 0, W, H)
    image = np.ascontiguousarray((color if source is None else source)[y0:y1, x0:x1, :channels]).copy()
    zz = np.ascontiguousarray(z[y0:y1, x0:x1])
    area = lambda r: (C.c_int32 * 4)(*r)
    ptr = lambda a: a.ctypes.data_as(C.POINTER(C.c_float))
    k = kernel_image; t = time.time()
    code = lib.openbokeh_render_deep(C.byref(p), ptr(image), channels, ptr(zz), C.byref(behind) if behind else None, area((x0, y0, x1, y1)),
                          area(region or (x0, y0, x1, y1)), ptr(k) if k is not None else None,
                          k.shape[1] if k is not None else 0, k.shape[0] if k is not None else 0, 4,
                          abort or C.cast(None, Abort), None, err, 512)
    return code, image, err.value.decode(), (time.time() - t) * 1000


def render_together(pictures, abort=None, region=None, **changes):
    """Renders (source, z, behind) pictures in one call."""
    p = Params(**{**BASE, **changes}); err = C.create_string_buffer(512); area = (C.c_int32 * 4)(0, 0, W, H)
    images = [np.ascontiguousarray(source).copy() for source, _, _ in pictures]; depths = [np.ascontiguousarray(z) for _, z, _ in pictures]
    list_ = (Picture * len(pictures))(*(Picture(i.ctypes.data, z.ctypes.data, C.pointer(b) if b else None) for i, z, (_, _, b) in zip(images, depths, pictures)))
    code = lib.openbokeh_render_pictures(C.byref(p), list_, len(pictures), 4, area, (C.c_int32 * 4)(*region) if region else area, None, 0, 0, 4, abort or C.cast(None, Abort), None, err, 512)
    return code, images, err.value.decode()


def padding(**changes):
    err = C.create_string_buffer(512)
    return lib.openbokeh_padding(C.byref(Params(**{**BASE, **changes})), err, 512), err.value.decode()


tone = lambda x: np.where(np.clip(x, 0, 1) <= .0031308, 12.92 * np.clip(x, 0, 1), 1.055 * np.clip(x, 0, 1) ** (1 / 2.4) - .055)
db = lambda a, b: 10 * np.log10(1 / max(np.mean((tone(a[..., :3]) - tone(b[..., :3])) ** 2), 1e-12))
failed = 0


def check(name, ok, note=""):
    global failed
    failed += not ok
    print(("ok    " if ok else "FAIL  ") + name, note)


code, full, err, ms = render(); code, full, err, ms = render()
check("matches the Blender render", code == 0 and db(full, ref) > 34, f"{db(full, ref):.2f} dB, no defocus {db(color, ref):.2f} dB, {ms:.0f} ms {err}")
c, img, e, _ = render(lens_model=0, f_stop=.25 * 2700 / 2675)
check("thin lens with corrected f-stop is the same", c == 0 and np.abs(img - full).max() < .02 * max(1, full.max()), f"{db(img, full):.1f} dB {e}")
c, img, e, _ = render(depth_math=1, z=1 / depth)
check("1/z depth is the same", c == 0 and db(img, full) > 60, f"{db(img, full):.1f} dB {e}")
c, img, e, _ = render(unit_mm=10, focus=270, z=depth * 100)
check("centimetre depth is the same", c == 0 and db(img, full) > 60, f"{db(img, full):.1f} dB {e}")
pad, e = padding()
r = (W // 4 + 3, H // 3 + 5, W // 2 + 11, H // 2 + 9)
f = (max(r[0] - pad, 0), max(r[1] - pad, 0), min(r[2] + pad, W), min(r[3] + pad, H))
c, img, e, _ = render(region=r, full=f)
part = img[r[1] - f[1]:r[3] - f[1], r[0] - f[0]:r[2] - f[0]]; whole = full[r[1]:r[3], r[0]:r[2]]
check("a cropped region is the same as the full frame", c == 0 and db(part, whole) > 50, f"padding {pad}, {db(part, whole):.1f} dB {e}")
for n in (1, 3):
    c, img, e, _ = render(channels=n)
    check(f"{n} channel image", c == 0 and np.isfinite(img).all() and np.abs(img[..., 0] - full[..., 0]).mean() < .01, e)
c, img, e, _ = render(front_mult=0); near = depth < 2.0
check("front multiplier 0 keeps the back blur", c == 0 and db(img[: H // 3], full[: H // 3]) > 35, f"{db(img[: H // 3], full[: H // 3]):.1f} dB {e}")
c, img, e, _ = render(front_mult=0, back_mult=0)
check("both multipliers 0 leaves the image alone", c == 0 and db(img, color) > 45, f"{db(img, color):.1f} dB {e}")
c, img, e, _ = render(focus_range=100, z=np.minimum(depth, 20))
check("a huge focus range leaves near and far sharp", c == 0 and db(img, color) > 40, f"{db(img, color):.1f} dB {e}")
c, img, e, _ = render(z=np.where(depth > 1e6, 0, depth).astype(np.float32))
check("empty depth counts as far away", c == 0 and db(img, full) > 45, f"{db(img, full):.1f} dB {e}")
disc = np.zeros((65, 65, 4), np.float32); yy, xx = np.mgrid[-1:1:65j, -1:1:65j]; disc[(xx ** 2 + yy ** 2) < 1] = 1
for name, kw in {"manual size": dict(mode=1), "2D blur": dict(mode=2), "blades": dict(kernel=1), "filter image": dict(kernel=2, kernel_image=disc),
                 "focus overlay": dict(output=1), "cat's eye": dict(catseye=.5), "axial": dict(axial=.5),
                 "spherical": dict(spherical=.5), "astigmatism": dict(astigmatism=.5),
                 "astigmatism, other way": dict(astigmatism=-.5), "coma": dict(coma=.6, coma_color=.3),
                 "coma, wing": dict(coma=1, coma_wing=1), "coma with everything else": dict(coma=-.4, astigmatism=.3, catseye=.5, spherical=.5, axial=.3), "lateral": dict(lateral=.01), "bloom": dict(bloom=.2),
                 "diffusion": dict(diffusion=.2), "half size proxy": dict(pixel_scale=.5)}.items():
    c, img, e, ms = render(**kw)
    check(name, c == 0 and np.isfinite(img).all() and np.abs(img[..., :3] - color[..., :3]).max() > 1e-3, f"{db(img, full):.1f} dB from default, {ms:.0f} ms {e}")
# A point of light right of the centre: a positive amount keeps it long along the line from the centre, a negative one across it.
point = np.zeros((H, W, 4), np.float32); point[..., 3] = 1; px, py = int(W * .88), H // 2; point[py - 1:py + 2, px - 1:px + 2, :3] = 100
for place, z in (("behind focus", 8.), ("in front of focus", 1.62)):
    for amount in (.5, -.5):
        for gpu in (1, 0):
            c, img, e, _ = render(source=point, z=np.full((H, W), z, np.float32), astigmatism=amount, use_gpu=gpu)
            lit = img[..., 1] > img[..., 1].max() / 2; along, across = lit.any(0).sum(), lit.any(1).sum()
            long, short = (along, across) if amount > 0 else (across, along)
            check(f"astigmatism {amount:+} {place} on the {'GPU' if gpu else 'CPU'}", c == 0 and long > short * 1.2, f"{along} px along, {across} px across {e}")
# The aspect ratio is width over height, for the disc and the blades. The long side keeps the size.
point[...] = 0; point[..., 3] = 1; point[H // 2, W // 2, :3] = 1e4
for name, shape in (("disc", dict(kernel=0)), ("blades", dict(kernel=1, blades=16, blade_curvature=1))):
    for gpu in (1, 0):
        sides = {}
        for aspect in (1, .5, .75, 1.33, 1.5, 2):
            c, img, e, _ = render(source=point, mode=2, size=60, max_size=60, aspect=aspect, use_gpu=gpu, **shape)
            lit = img[..., 1] > img[..., 1].max() * .4; sides[aspect] = (int(lit.any(0).sum()), int(lit.any(1).sum())) if c == 0 else (0, 1)
        slack = 2; long = sides[1][0]
        good = all(abs(w - long * min(a, 1)) <= slack and abs(h - long / max(a, 1)) <= slack for a, (w, h) in sides.items())
        check(f"aspect ratio of the {name}, on the {'GPU' if gpu else 'CPU'}", good, " ".join(f"{a}: {w}x{h}" for a, (w, h) in sides.items()) + e)
# From deep: a sharp texture behind the focus, through a blurred red veil in front of it that covers 30% of every pixel.
veil, back = np.array([.8, .1, .1, 1], np.float32), color.copy(); back[..., 3] = 1; pixels = np.arange(H * W); inner = np.s_[40:-40, 40:-40]
split = Behind(pixels, np.full(H * W, 2.701), np.full(H * W, .3), back.reshape(-1, 4)); mixed = veil * .3 + back * .7
for gpu in (1, 0):
    c, img, e, _ = render(source=mixed, z=np.full((H, W), 2., np.float32), behind=split, use_gpu=gpu)
    check(f"both sides of the focus in one pixel, on the {'GPU' if gpu else 'CPU'}", c == 0 and db(img[inner], mixed[inner]) > 50, f"{db(img[inner], mixed[inner]):.1f} dB {e}")
c, img, e, _ = render(source=mixed, z=np.full((H, W), 2., np.float32)); check("the same without deep blurs both", c == 0 and db(img[inner], mixed[inner]) < 40, f"{db(img[inner], mixed[inner]):.1f} dB {e}")
# Two pictures in one call, as the node renders the clear surfaces of a deep image beside the rest.
few = np.zeros((H, W, 4), np.float32); few[H // 3:H // 3 + 40, W // 3:W // 3 + 40] = .4
pair = [(mixed, np.full((H, W), 2., np.float32), split), (few, np.full((H, W), 6., np.float32), Behind(pixels[:0], [], [], back[0, :0]))]
for gpu in (1, 0):
    c, both, e = render_together(pair, use_gpu=gpu)
    alone = [render(source=x, z=z, behind=b, use_gpu=gpu)[1] for x, z, b in pair]
    total = sum(alone); total /= np.maximum(total[..., 3:], 1)
    check(f"two pictures at once are the sum of both one by one, on the {'GPU' if gpu else 'CPU'}", c == 0 and np.allclose(both[0], total, atol=1e-6) and not both[1].any(), e)
# A clear strip hides part of a back that is blurred further. The light around it stays whole, and an opening stays open.
strip = np.zeros((H, W, 4), np.float32); strip[:, W // 4:W // 4 + 3] = .6; back_only = np.full((H, W, 4), 1, np.float32); back_only[:, W // 2:] = 0; back_only[:, W // 4:W // 4 + 3] = .4
deep = np.full((H, W), 6., np.float32); front = deep.copy(); front[:, W // 4:W // 4 + 3] = 3
for gpu in (1, 0):
    device = dict(use_gpu=gpu); c, (both, _), e = render_together([(back_only, deep, None), (strip, front, None)], **device)
    gone = [render(source=x, z=z, **device)[1] for x, z in ((back_only, deep), (strip, front))]; row = H // 2; old = sum(gone)[row, :, 3]; new = both[row, :, 3]
    check(f"light around a clear strip stays whole, on the {'GPU' if gpu else 'CPU'}", c == 0 and old[:W // 3].min() < .98 and new[:W // 3].min() > .99 and np.allclose(old[W * 5 // 12:], new[W * 5 // 12:], atol=1e-6), f"alpha {old[:W // 3].min():.3f} before, {new[:W // 3].min():.3f} now {e}")
# Bloom asks how bright the light is that arrives in all: half of it from glass and half from behind the glass is still one highlight.
light = color * np.float32([2, 2, 2, 1]); glass = light * .4; far = np.full((H, W), 6., np.float32); r = (W // 3, H // 3, W // 3 * 2, H // 3 * 2); inside = np.s_[r[1]:r[3], r[0]:r[2]]
for gpu in (1, 0):
    device = dict(use_gpu=gpu); effects = dict(bloom=.6, lateral=.01, diffusion=.2, **device); halves = [(light - glass, far, None), (glass, far, None)]
    c, (both, rest), e = render_together(halves, **effects); flat, plain = (render(source=light, z=far, **k)[1] for k in (effects, device))
    c2, (part, _), _ = render_together(halves, region=r, **effects); apart = lambda a, b: float(np.abs(tone(a) - tone(b))[..., :3].max() * 255)
    limit = 1; off, own = apart(both, flat), apart(plain, flat)
    check(f"bloom of two pictures is that of their sum, on the {'GPU' if gpu else 'CPU'}", c == 0 and off < limit < own and not rest.any(), f"{off:.3f} of 255 off, the effects are {own:.0f} {e}")
    check("and the same in a part of the picture", c2 == 0 and apart(part[inside], both[inside]) < .5)
c, _, e = render_together([pair[0], (*pair[1][:2], Behind([H * W], [3], [.5], back[0, :1]))]); check("a wrong second picture gives a message", c == 2 and "outside" in e, e)
c, _, e = render_together(pair, abort=Abort(lambda _: True)); check("abort stops both pictures", c == 1, e)
c, _, e, _ = render(behind=Behind([H * W], [3], [.5], back[0, :1])); check("a split pixel outside the image gives a message", c == 2 and "outside" in e, e)
c, _, e, _ = render(kernel=2); check("missing filter gives a message", c == 2 and "filter" in e, e)
n, e = padding(focus=0); check("focus 0 gives a message", n == -1 and bool(e), e)
n, e = padding(unit_mm=1); check("wrong world scale gives a message", n == -1 and "world scale" in e, e)
c, _, e, ms = render(abort=Abort(lambda _: True)); check("abort stops the render", c == 1, f"{ms:.0f} ms")
c, img, e, _ = render(); check("renders again after an abort", c == 0 and np.array_equal(img, full) or db(img, full) > 80, e)
print("FAILED" if failed else "all passed", failed or ""); sys.exit(bool(failed))
