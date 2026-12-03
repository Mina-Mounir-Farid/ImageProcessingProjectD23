"""Robust HTTP download helper (streaming, progress bar, retries, atomic rename)."""
from __future__ import annotations

import time
from pathlib import Path

import requests
from tqdm import tqdm


def download_file(
    url: str,
    dest: str | Path,
    retries: int = 3,
    timeout: float = 60.0,
    chunk_size: int = 1 << 20,
    show_progress: bool = True,
) -> Path:
    """Download `url` to `dest`. Skips if `dest` already exists and is non-empty."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                with open(tmp, "wb") as f, tqdm(
                    total=total or None,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                    disable=not show_progress,
                    leave=False,
                ) as bar:
                    for block in r.iter_content(chunk_size):
                        f.write(block)
                        bar.update(len(block))
            if total and tmp.stat().st_size != total:
                raise OSError(f"incomplete download: {tmp.stat().st_size} of {total} bytes")
            tmp.replace(dest)
            return dest
        except (requests.RequestException, OSError):
            if attempt == retries:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(2 * attempt)
    return dest
