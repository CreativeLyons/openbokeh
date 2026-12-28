#!/usr/bin/env python3
"""Takes the files a plugin build needs out of Foundry's Linux installers: Nuke's include folder and libDDImage.so.

nuke_files.py INSTALLER.tgz ... --to FOLDER

The installer is a shell script with a compressed tar behind it, so nothing is installed and Linux is not needed. About
32 MB for each Nuke lands in FOLDER/Nuke16.1v2. These files are Foundry's: keep them on your own machine and out of git.
"""
import argparse, gzip, re, sys, tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def unpack(installer, to):
    name = re.match(r"(Nuke.+)-linux-x86_64\.tgz$", installer.name)
    if not name: return f"{installer.name}: not a Linux installer of Nuke"
    out, part = to / name[1], to / (name[1] + ".part")
    if out.exists(): return f"{name[1]}: already there"
    with tarfile.open(installer, "r|gz", bufsize=1 << 20) as outer:
        run = next((outer.extractfile(m) for m in outer if m.name.endswith(".run")), None)
        if run is None: return f"{installer.name}: no .run file inside"
        script = 0
        for script, line in enumerate(iter(run.readline, b""), 1):
            start = re.match(rb"tail .*\+(\d+) \"\$0\" \| gunzip", line)
            if start: break
            if script > 5000: return f"{installer.name}: the installer has a layout this script does not know"
        for _ in range(int(start[1]) - 1 - script): run.readline()
        library = headers = False
        with gzip.GzipFile(fileobj=run) as data, tarfile.open(fileobj=data, mode="r|", bufsize=1 << 20) as inner:
            for m in inner:
                path = Path(re.sub(r"^\./", "", m.name))
                if path.parts and re.match(r"Nuke\d", path.parts[0]) and len(path.parts) > 1: path = Path(*path.parts[1:])
                wanted = path.parts[:1] == ("include",) or str(path) == "libDDImage.so"
                if m.isfile() and wanted and ".." not in path.parts:
                    (part / path).parent.mkdir(parents=True, exist_ok=True); (part / path).write_bytes(inner.extractfile(m).read())
                    library |= path.name == "libDDImage.so"; headers |= path.name == "ddImageVersionNumbers.h"
                elif library and headers and not wanted: break   # both are complete: the rest of the 8 GB is not read
    if not (library and headers): return f"{installer.name}: include folder or libDDImage.so not found"
    part.rename(out); return f"{name[1]}: done"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("installers", nargs="+", type=Path); ap.add_argument("--to", type=Path, required=True); a = ap.parse_args()
    a.to.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(unpack, a.installers, [a.to] * len(a.installers)))
    print("\n".join(results))
    if any(not r.endswith((": done", ": already there")) for r in results): sys.exit(1)


if __name__ == "__main__":
    main()
