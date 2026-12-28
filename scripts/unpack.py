"""Decompress the force-constant files of data/ (*.xml.xz -> *.xml, next to the compressed file), so that the anphon
and ALAMODE input files, which refer to the *.xml names with relative paths, can be run in place.
usage: python unpack.py [--remove]   (--remove deletes each .xz after decompression)"""
import lzma
import shutil
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
remove = "--remove" in sys.argv[1:]
n = 0
for xz in sorted(DATA.rglob("*.xz")):
    out = xz.with_suffix("")
    if not out.exists():
        with lzma.open(xz, "rb") as f, open(out, "wb") as g:
            shutil.copyfileobj(f, g)
        n += 1
    if remove:
        xz.unlink()
print(f"{n} files decompressed under {DATA}")
