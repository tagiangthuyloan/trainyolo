from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path

from utils.misc import load_json


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading weights: {url}")
    print(f"Saving to: {dest}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            with tmp.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0 and downloaded % (10 * 1024 * 1024) < len(chunk):
                        pct = 100.0 * downloaded / total
                        print(f"  {downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.0f}%)")
    except urllib.error.URLError as exc:
        if tmp.exists():
            tmp.unlink()
        raise FileNotFoundError(
            f"Could not download checkpoint from {url}\n"
            f"Reason: {exc}\n"
            "Upload models/best.pth to a GitHub Release (or Hugging Face) and set the URL in models/weights.json."
        ) from exc
    tmp.replace(dest)


def _load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        return {}
    data = load_json(manifest_path)
    return data if isinstance(data, dict) else {}


def ensure_checkpoint(checkpoint_path: str | Path, manifest_path: str | Path | None = None) -> Path:
    checkpoint = Path(checkpoint_path)
    if checkpoint.exists():
        return checkpoint

    manifest = Path(manifest_path or checkpoint.parent / "weights.json")
    entry = _load_manifest(manifest).get(checkpoint.name)
    if not entry:
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            f"No download entry for '{checkpoint.name}' in {manifest}.\n"
            "Either place the file locally or add a URL in models/weights.json."
        )

    url = entry.get("url")
    if not url:
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            f"Set 'url' for '{checkpoint.name}' in {manifest}."
        )

    _download_file(url, checkpoint)

    expected_sha256 = entry.get("sha256")
    if expected_sha256:
        actual = _sha256_file(checkpoint)
        if actual.lower() != str(expected_sha256).lower():
            checkpoint.unlink(missing_ok=True)
            raise ValueError(
                f"Downloaded checkpoint checksum mismatch for {checkpoint.name}.\n"
                f"Expected: {expected_sha256}\nGot: {actual}"
            )

    print(f"Checkpoint ready: {checkpoint}")
    return checkpoint
