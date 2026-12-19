"""Download the pretrained models at the revisions pinned in settings.py, and install the YOLO weights.

    .venv-seg/bin/python scripts/fetch_models.py --yolo-from <file or https URL>
    .venv-seg/bin/python scripts/fetch_models.py --check      # verify what is there, without network access

  Gemma 4 E4B-it   -> models/gemma-4-E4B-it (about 15 GB). Gated on Hugging Face: accept Google's Gemma terms on the
                      model page and log in once (.venv-seg/bin/hf auth login); the token stays in ~/.cache/huggingface.
  Grounding DINO   -> the Hugging Face cache (~/.cache/huggingface/hub, about 0.9 GB)
  SAM 2.1 tiny     -> the Hugging Face cache (about 0.3 GB)
  YOLO11s-seg r1   -> weights/yolo11s_seg_r1.pt (20.5 MB, our fine-tune; not on any public hub: see README, "Models").
                      Copied or downloaded from --yolo-from and accepted only if its SHA-256 matches settings.py.
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import settings  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def yolo(source: str | None, check: bool) -> bool:
    dest = settings.YOLO_WEIGHTS
    if not check and source and not (dest.exists() and sha256(dest) == settings.YOLO_WEIGHTS_SHA256):
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".partial")
        if source.startswith("https://"):
            urllib.request.urlretrieve(source, part)
        else:
            shutil.copyfile(source, part)
        if sha256(part) != settings.YOLO_WEIGHTS_SHA256:
            part.unlink()
            sys.exit(f"YOLO weights from {source}: SHA-256 does not match settings.YOLO_WEIGHTS_SHA256")
        part.replace(dest)
    ok = dest.exists() and sha256(dest) == settings.YOLO_WEIGHTS_SHA256
    print(f"[models] YOLO weights {dest.name}: {'verified' if ok else 'MISSING or wrong checksum (pass --yolo-from)'}")
    return ok


def hub(check: bool) -> bool:
    from huggingface_hub import snapshot_download
    ok = True
    for repo, rev, local in [(settings.GEMMA_MODEL, settings.GEMMA_REVISION, settings.GEMMA_LOCAL_DIR),
                             (settings.GROUNDING_DINO, settings.GROUNDING_DINO_REVISION, None),
                             (settings.SAM, settings.SAM_REVISION, None)]:
        try:
            if local is not None and check:  # the local copy has no cache entry to look up; check its files
                found = (local / "config.json").exists() and any(local.glob("*.safetensors"))
                if not found:
                    raise FileNotFoundError(local)
            else:
                snapshot_download(repo, revision=rev, local_dir=local, local_files_only=check)
            print(f"[models] {repo} @ {rev[:12]}: {'present' if check else 'downloaded and verified'}")
        except Exception as e:  # report every model, then fail
            ok = False
            print(f"[models] {repo} @ {rev[:12]}: NOT available ({type(e).__name__}: {e})")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify without network access")
    ap.add_argument("--yolo-from", help="file path or https URL of yolo11s_seg_r1.pt")
    a = ap.parse_args(argv)
    ok = yolo(a.yolo_from, a.check)
    ok = hub(a.check) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
