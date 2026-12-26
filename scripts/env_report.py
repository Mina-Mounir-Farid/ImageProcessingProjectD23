"""Environment and checksum report for reproducibility (Phase 3).

Usage:  python scripts/env_report.py [--out outputs/env.txt]
Prints the report and saves it to outputs/env.txt.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PACKAGES = [  # (label, distribution names)
    ("torch", ("torch",)),
    ("torchvision", ("torchvision",)),
    ("sam2", ("SAM-2", "SAM_2", "sam2")),
    ("cv2 (opencv-python)", ("opencv-python", "opencv-python-headless")),
    ("numpy", ("numpy",)),
    ("scipy", ("scipy",)),
    ("pandas", ("pandas",)),
    ("matplotlib", ("matplotlib",)),
    ("pycocotools", ("pycocotools",)),
    ("pytest", ("pytest",)),
]
HASH_FILES = ["configs/default.yaml", "data/subset/subset_ids.json", "data/subset/timing_tasks.json",
              "data/subset/study_tasks.json"]


def _dist_version(names: tuple[str, ...]) -> str:
    for n in names:
        try:
            return metadata.version(n)
        except metadata.PackageNotFoundError:
            continue
    return "not installed"


def _sam2_revision() -> str:
    """Commit / archive hash recorded in the installed SAM-2 distribution metadata."""
    import json

    for n in ("SAM-2", "SAM_2", "sam2"):
        try:
            dist = metadata.distribution(n)
        except metadata.PackageNotFoundError:
            continue
        try:
            txt = dist.read_text("direct_url.json")
            if txt:
                info = json.loads(txt)
                rev = info.get("vcs_info", {}).get("commit_id")
                url = info.get("url", "")
                sha = info.get("archive_info", {}).get("hashes", {}).get("sha256")
                parts = [p for p in (f"commit {rev}" if rev else "", url, f"sha256 {sha}" if sha else "") if p]
                if parts:
                    return "; ".join(parts)
        except Exception:
            pass
    return "unknown"


def _ram_gb() -> str:
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names:
            return f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30:.1f} GiB"
    except Exception:
        pass
    try:  # Windows
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))  # type: ignore[attr-defined]
        return f"{ms.ullTotalPhys / 2**30:.1f} GiB"
    except Exception:
        return "unknown"


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "n/a (not a git checkout)"
    except Exception:
        return "n/a (git unavailable)"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_report() -> str:
    now = dt.datetime.now().astimezone()
    lines = ["annotool environment report", "=" * 60,
             f"Timestamp        : {now.isoformat(timespec='seconds')} (local, UTC{now.strftime('%z')[:3]}:{now.strftime('%z')[3:]})",
             f"Timestamp (UTC)  : {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
             "", "[System]",
             f"OS               : {platform.system()} {platform.release()}",
             f"Platform         : {platform.platform()}",
             f"Machine          : {platform.machine()}",
             f"CPU              : {_cpu_name()}",
             f"Logical cores    : {os.cpu_count()}",
             f"RAM              : {_ram_gb()}",
             "", "[Python]",
             f"Python version   : {platform.python_version()} ({sys.executable})",
             "", "[Packages]"]
    for label, names in PACKAGES:
        v = _dist_version(names)
        if label == "sam2":
            v += f"  [{_sam2_revision()}]"
        lines.append(f"{label:20s}: {v}")
    lines += ["", "[SHA-256 of configuration / task files]"]
    for rel in HASH_FILES:
        p = ROOT / rel
        lines.append(f"{rel:36s}: {sha256(p) if p.exists() else 'missing'}")
    lines += ["", "[SHA-256 of checkpoints]"]
    ckpts = sorted((ROOT / "checkpoints").glob("*.pt")) if (ROOT / "checkpoints").is_dir() else []
    if ckpts:
        for p in ckpts:
            lines.append(f"{'checkpoints/' + p.name:36s}: {sha256(p)}  ({p.stat().st_size / 1e6:.1f} MB)")
    else:
        lines.append("(no checkpoints present in checkpoints/)")
    lines += ["", "[Git]",
              f"Branch           : {_git('rev-parse', '--abbrev-ref', 'HEAD')}",
              f"HEAD commit      : {_git('rev-parse', 'HEAD')}"]
    dirty = _git("status", "--porcelain")
    lines.append(f"Working tree     : {'clean' if dirty == '' else ('n/a' if dirty.startswith('n/a') else 'uncommitted changes present')}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/env.txt")
    args = ap.parse_args()
    report = build_report()
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"[ok] saved {out}")


if __name__ == "__main__":
    main()
