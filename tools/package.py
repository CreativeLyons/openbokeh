#!/usr/bin/env python3
"""Builds the openBokeh plugin for every Nuke from 15.0 up and packs all of them in one zip in dist/.

package.py [--only 16.1 17.0 ...] [--nuke FOLDER ...] [--install]
package.py --join

--only      just these versions. The zip then holds only these, and its name says so
--nuke      folders that hold Nuke's program and its include folder. Default: the newest release of each version in /Applications
--install   also put the plugins in this checkout's openBokeh folder, for a Nuke that loads them from here
--join      no building: checks that the full Mac and Linux zips in dist/ belong together, and also writes both in one, openBokeh-VERSION.zip

On Linux it runs in the container of tools/linux/build.sh, and --nuke is needed.

A plugin only loads in the minor version it was built for (16.0 and 16.1 differ), so each gets its own folder:
openBokeh/builds/Mac/Nuke16_1. init.py picks the right one, menu.py adds the node to the Filter menu.
Nuke is not started and no licence is used. Personal folder names are kept out of the build.
"""
import argparse, json, os, platform, re, subprocess as sp, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = "openbokeh-nuke"
OLDEST_MACOS = "11.0"   # as Nuke 15. Without this the C++ part is built for the macOS of this machine only
LINUX = sys.platform == "linux"
SYSTEM, SUFFIX = ("Linux", "so") if LINUX else ("Mac", "dylib")
NEWEST_GLIBC = (2, 28)   # as Rocky and Alma 8. A plugin that asks for a newer one does not load there
OLDEST = 15   # Nuke 15 is the first one built for Apple Silicon and C++17


def nuke_version(nuke):
    """(major, minor, name), such as (16, 1, "16.1v2"), from Nuke's own headers."""
    text = (nuke / "include/DDImage/ddImageVersionNumbers.h").read_text()
    major, minor = (int(re.search(rf"#define\s+kDDImageVersion{part}Num\s+(\d+)", text)[1]) for part in ("Major", "Minor"))
    return major, minor, f"{major}.{minor}{re.search(r'kDDImageVersionReleaseStr +.(v[^\"]+)', text)[1]}"


def installed_nukes():
    """The newest release of each minor version in /Applications, from Nuke 15 up."""
    found = {}
    for p in Path("/Applications").glob("Nuke*/Nuke*.app/Contents/MacOS"):
        if not (p / "include/DDImage").is_dir(): continue
        major, minor, name = nuke_version(p); release = int(re.search(r"v(\d+)", name)[1])
        if major >= OLDEST and release > found.get((major, minor), (0,))[0]: found[major, minor] = (release, p)
    return [found[k][1] for k in sorted(found)]


def third_party(meta):
    """The licence texts of every library that ends up in the plugin."""
    packages = {p["id"]: p for p in meta["packages"]}; nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    start = next(i for i, p in packages.items() if p["name"] == CRATE); seen, todo = set(), [start]
    while todo:
        i = todo.pop()
        if i in seen: continue
        seen.add(i); todo += [d["pkg"] for d in nodes[i]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
    own = ROOT / "tools/licences"   # texts for the few crates that come without one
    rust = (own / "rust-standard-library.txt").read_text()
    out, missing = [f"Libraries in the openBokeh plugin, with their licences.\n\n{'=' * 80}\nRust standard library\n{rust}\n"], []
    for p in sorted((packages[i] for i in seen if packages[i]["source"]), key=lambda p: p["name"]):
        out.append(f"{'=' * 80}\n{p['name']} {p['version']}\nLicence: {p['license']}\n{p['repository'] or ''}\n")
        files = [f for f in sorted(Path(p["manifest_path"]).parent.iterdir()) if f.is_file() and re.match(r"(?i)(licen[cs]e|copying|notice|unlicense)", f.name)]
        if not files: files = [f for f in [own / ("objc2.txt" if "madsmtm/objc2" in (p["repository"] or "") else f"{p['name']}.txt")] if f.exists()]
        if not files: missing.append(p["name"])
        out += [f"--- {f.name}\n{f.read_text(errors='replace')}\n" for f in files]
    return "\n".join(out), missing


def build(nuke, name, target):
    """Builds the plugin against one Nuke and checks the result. The engine is only compiled for the first one."""
    flags = f"--remap-path-prefix={Path.home()}=/home --remap-path-prefix={ROOT}=/openBokeh"
    env = {**os.environ, "NUKE_SOURCE_PATH": str(nuke), "MACOSX_DEPLOYMENT_TARGET": OLDEST_MACOS, "CARGO_TARGET_DIR": str(target), "RUSTFLAGS": f"{os.environ.get('RUSTFLAGS', '')} {flags}".strip()}
    print("building for Nuke", name, "with", nuke, flush=True)
    sp.run(["cargo", "build", "--release", "--locked", "-p", CRATE], cwd=ROOT, env=env, check=True)
    lib = target / f"release/libopenbokeh_nuke.{SUFFIX}"
    if "libDDImage" not in sp.run(["readelf", "-d", str(lib)] if LINUX else ["otool", "-L", str(lib)], check=True, capture_output=True, text=True).stdout: sys.exit("the build is not linked to Nuke")
    if LINUX:
        symbols = sp.run(["objdump", "-T", str(lib)], check=True, capture_output=True, text=True).stdout
        glibc = max(tuple(map(int, v.split("."))) for v in re.findall(r"GLIBC_([\d.]+)", symbols))
        if glibc > NEWEST_GLIBC: sys.exit(f"the build needs glibc {'.'.join(map(str, glibc))}, which Rocky 8 does not have")
    data = lib.read_bytes()
    if str(Path.home()).encode() in data: sys.exit("the build contains your home folder's name")
    return data


def join():
    """Puts the zips of both systems together. Stops when they do not belong together, so no half release gets out."""
    version = re.search(r'^version = "(.+)"', (ROOT / f"crates/{CRATE}/Cargo.toml").read_text(), re.M)[1]; dist = ROOT / "dist"
    parts = {"Mac": dist / f"openBokeh-{version}-macos-arm64.zip", "Linux": dist / f"openBokeh-{version}-linux-x86_64.zip"}
    for system, path in parts.items():
        if not path.exists(): sys.exit(f"no {system} zip: {path.name} is not in dist/")
    out = dist / f"openBokeh-{version}.zip"; tmp = out.with_suffix(".tmp")
    files, nukes = {}, {}
    for system, path in parts.items():
        with zipfile.ZipFile(path) as z:
            if z.testzip(): sys.exit(f"{path.name} is damaged")
            nukes[system] = {i.filename.split("/")[3] for i in z.infolist() if i.filename.startswith(f"openBokeh/builds/{system}/")}
            for i in z.infolist():
                name = i.filename; data = z.read(i)
                if files.setdefault(name, (i, data))[1] != data: sys.exit(f"{name} differs between the zips: build both systems again")
    if nukes["Mac"] != nukes["Linux"]: sys.exit(f"only on one system: {', '.join(sorted(nukes['Mac'] ^ nukes['Linux']))}")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, (i, data) in sorted(files.items()):
            entry = zipfile.ZipInfo(name, i.date_time); entry.external_attr = i.external_attr; entry.compress_type = zipfile.ZIP_DEFLATED; z.writestr(entry, data)
    os.replace(tmp, out); print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB with", ", ".join(sorted(nukes["Mac"])), "for Mac and Linux")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="VERSION"); ap.add_argument("--nuke", type=Path, nargs="+"); ap.add_argument("--install", action="store_true"); ap.add_argument("--join", action="store_true"); a = ap.parse_args()
    if a.join: return join()
    if sys.platform not in ("darwin", "linux"): sys.exit("only the Mac and Linux builds are set up so far")
    nukes = [(n, *nuke_version(n)) for n in (p.resolve() for p in a.nuke or installed_nukes())]
    if a.only:
        missing = set(a.only) - {f"{major}.{minor}" for _, major, minor, _ in nukes}
        if missing: sys.exit(f"no Nuke {', '.join(sorted(missing))} found: give its folder with --nuke")
        nukes = [n for n in nukes if f"{n[1]}.{n[2]}" in a.only]
    if not nukes: sys.exit("no Nuke in /Applications: give its folder with --nuke")
    machine = platform.machine(); target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "plugin"
    meta = json.loads(sp.run(["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", f"{'aarch64' if machine == 'arm64' else machine}-{'unknown-linux-gnu' if LINUX else 'apple-darwin'}"], cwd=ROOT, check=True, capture_output=True, text=True).stdout)
    version = next(p["version"] for p in meta["packages"] if p["name"] == CRATE); texts, missing = third_party(meta)
    if missing: sys.exit(f"no licence text for {', '.join(missing)}: put it in tools/licences/NAME.txt")
    libs = {f"Nuke{major}_{minor}": build(nuke, name, target) for nuke, major, minor, name in nukes}

    dist = ROOT / "dist"; dist.mkdir(exist_ok=True); part = "-" + "-".join(libs) if a.only or (a.nuke and not LINUX) else ""; out = dist / f"openBokeh-{version}{part}-{"linux" if LINUX else "macos"}-{machine}.zip"; tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "openBokeh/init.py", "openBokeh/init.py"); z.write(ROOT / "openBokeh/menu.py", "openBokeh/menu.py")
        for folder, data in libs.items():
            entry = zipfile.ZipInfo.from_file(target / f"release/libopenbokeh_nuke.{SUFFIX}", f"openBokeh/builds/{SYSTEM}/{folder}/openBokeh.{SUFFIX}"); entry.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(entry, data)
        short = ROOT / "openBokeh/README.md"   # the big README shows pictures that the zip does not carry
        for f in (ROOT / "LICENSE", ROOT / "NOTICE.md", short if short.exists() else ROOT / "README.md"): z.write(f, f"openBokeh/{f.name}")
        z.writestr(f"openBokeh/THIRD_PARTY_LICENSES_{SYSTEM}.txt", texts)   # each system has libraries of its own
    os.replace(tmp, out); print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")
    if a.install:
        for folder, data in libs.items():
            to = ROOT / f"openBokeh/builds/{SYSTEM}/{folder}/openBokeh.{SUFFIX}"; to.parent.mkdir(parents=True, exist_ok=True)
            new = to.with_suffix(".new"); new.write_bytes(data); new.chmod(0o755); os.replace(new, to); print("installed", to)   # never write into a plugin that is loaded


if __name__ == "__main__":
    main()
