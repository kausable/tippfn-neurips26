"""Download of upstream baseline files into a local cache, checked by SHA-256.

The cache is ``$TIPPFN_CACHE`` (default ``~/.cache/tippfn``).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


def cache_dir() -> Path:
    return Path(os.environ.get("TIPPFN_CACHE", Path.home() / ".cache" / "tippfn"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, checksum: str, name: str) -> Path:
    """Path of ``name`` in the cache, downloaded from ``url`` if missing.

    Raises:
        ValueError: If the download does not have the expected SHA-256.
    """
    path = cache_dir() / "baselines" / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        with urlopen(url, timeout=120) as response:  # noqa: S310 - pinned URLs
            shutil.copyfileobj(response, tmp)
    tmp_path = Path(tmp.name)
    got = sha256(tmp_path)
    if got != checksum:
        tmp_path.unlink()
        raise ValueError(f"{url}: SHA-256 {got} does not match {checksum}")
    tmp_path.replace(path)
    return path
