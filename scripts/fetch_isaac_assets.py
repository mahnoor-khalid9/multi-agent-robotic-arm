"""Fetch the NVIDIA Isaac Sim 6.1 props the scenes use (YCB Axis_Aligned, Shapes, one mug) from NVIDIA's asset server.

    python3 scripts/fetch_isaac_assets.py           # -> data/assets/isaac_6.1/ (about 230 MB; ignored by git)
    python3 scripts/fetch_isaac_assets.py --check   # verify the local files without network access

The file lists are committed: data/assets/isaac_6.1/ASSETS_MANIFEST.json (URL, size and the server's ETag, which is the
MD5 of single-part uploads) and assets/snack_kitchen/coffee_mug.json (URL, size, SHA-256). Every file is checked.
NVIDIA's Isaac Sim asset terms apply; the files are not redistributed here (see THIRD_PARTY_LICENSES.md).
"""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wanted() -> list[dict]:
    """[{file, url, size, md5|sha256}] for every Isaac file the scenes reference."""
    files = [{"file": m["file"], "url": m["url"], "size": m["size"], **({} if "-" in m["etag"] else {"md5": m["etag"]})}
             for m in json.loads((ROOT / "data/assets/isaac_6.1/ASSETS_MANIFEST.json").read_text())]
    files += [{"file": m["file"], "url": m["url"], "size": m["bytes"], "sha256": m["sha256"]}
              for m in json.loads((ROOT / "assets/snack_kitchen/coffee_mug.json").read_text())["files"]]
    return files


def valid(path: Path, spec: dict) -> bool:
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    algo = "sha256" if "sha256" in spec else "md5" if "md5" in spec else None
    return algo is None or hashlib.new(algo, path.read_bytes()).hexdigest() == spec[algo]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify local files without network access")
    args = ap.parse_args(argv)
    files = wanted()
    pending = [s for s in files if not valid(ROOT / s["file"], s)]
    for n, spec in enumerate([] if args.check else pending, 1):
        path = ROOT / spec["file"]
        if not path.resolve().is_relative_to((ROOT / "data/assets").resolve()):
            raise ValueError(f"asset path leaves data/assets: {spec['file']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".partial")
        urllib.request.urlretrieve(spec["url"], part)
        if not valid(part, spec):
            part.unlink()
            raise ValueError(f"size or checksum mismatch: {spec['url']}")
        part.replace(path)
        print(f"[isaac assets] {n}/{len(pending)} {spec['file']}", flush=True)
    if args.check:
        for spec in pending:
            print(f"missing or invalid: {spec['file']}")
        print(f"[isaac assets] {len(files) - len(pending)}/{len(files)} files verified")
        return int(bool(pending))
    print(f"[isaac assets] {len(files)} files verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
