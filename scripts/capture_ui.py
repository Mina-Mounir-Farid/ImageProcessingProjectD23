"""Capture real screenshots of the application windows (launcher + annotator).

Complements scripts/make_screenshots.py, which renders the image canvas through the tool's own
renderer. That one cannot show the *application*: the main menu, the guided study screen, the
loading screen, or the annotator's control sidebar. This script drives the real Tk windows and
grabs them from the screen, so the figures show the shipped UI chrome exactly as a user sees it.

Panels
  m3_app_menu       main menu
  m3_app_study      guided study screen, with per-block progress
  m3_app_loading    the loading screen (the window stays up while SAM 2 loads)
  m3_app_annotator  the annotator: image canvas, control sidebar and status bar

Needs a desktop session (it grabs from the screen) and runs on Windows/macOS; on a headless box it
exits with a clear message instead of producing blank images.

Usage:  python scripts/capture_ui.py [--out outputs/figures]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from annotool.config import load_config, path_of              # noqa: E402
from annotool.eval.report_utils import copy_to_report         # noqa: E402

SETTLE_S = 0.45          # let Tk finish drawing before grabbing
PAD = 2                  # trim the 1 px window border the grab picks up


def window_rect(window) -> tuple[int, int, int, int]:
    """True on-screen rectangle of the top-level window, title bar included.

    winfo_rootx/rooty give the *client* origin, so grabbing from there clips the frame on one side
    and spills onto the desktop on the other. On Windows the frame handle gives the real rect.
    """
    try:
        import ctypes
        from ctypes import wintypes

        hwnd = int(window.wm_frame(), 16)
        rect = wintypes.RECT()
        if ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return rect.left, rect.top, rect.right, rect.bottom
    except Exception:
        pass
    x, y = window.winfo_rootx(), window.winfo_rooty()
    return x, y, x + window.winfo_width(), y + window.winfo_height()


def maximize(window) -> None:
    """Maximised is the honest way to show these screens: it is how the tool is used, and it
    avoids clipping the right-hand column of the study screen on a narrow window."""
    try:
        window.state("zoomed")              # Windows
    except Exception:
        try:
            window.attributes("-zoomed", True)
        except Exception:
            window.geometry(f"{window.winfo_screenwidth()}x{window.winfo_screenheight()}+0+0")


def grab(window, path: Path, pad: int = PAD):
    """Screenshot one Tk window, after letting the layout settle."""
    from PIL import ImageGrab

    for _ in range(6):
        window.update_idletasks()
        window.update()
        time.sleep(SETTLE_S / 4)
    left, top, right, bottom = window_rect(window)
    sw, sh = window.winfo_screenwidth(), window.winfo_screenheight()
    # a maximised window reports a rect slightly outside the screen; clamp so the grab stays on it
    box = (max(0, left + pad), max(0, top + pad), min(sw, right - pad), min(sh, bottom - pad))
    img = ImageGrab.grab(bbox=box)
    img.save(path)
    print(f"  [ok] {path.name}  {img.width}x{img.height}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out) if args.out else path_of(cfg, "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    try:
        from PIL import ImageGrab  # noqa: F401
    except ImportError:
        sys.exit("Pillow is required: pip install pillow")

    from annotool.tool.launcher import Launcher

    try:
        app = Launcher(args.config)
    except Exception as exc:
        sys.exit(f"No desktop session available ({exc}); run this on a machine with a display.")

    root = app.root
    maximize(root)
    root.update()
    root.lift()
    root.attributes("-topmost", True)        # keep it clear of other windows while grabbing

    # ------------------------------------------------------------------ 1. main menu
    app.show_main()
    written.append(grab(root, out_dir / "m3_app_menu.png"))

    # ------------------------------------------------------------------ 2. study screen
    app.show_study()
    written.append(grab(root, out_dir / "m3_app_study.png"))

    # ------------------------------------------------------------------ 3. loading screen
    app.show_loading("Free annotation - SAM 2", needs_model=True)
    app._status.configure(text="Loading SAM 2 checkpoint...")
    app._detail.configure(text="sam2.1_hiera_tiny.pt - this is the slow step, about 1-5 s on CPU.")
    written.append(grab(root, out_dir / "m3_app_loading.png"))

    root.attributes("-topmost", False)
    root.destroy()

    # ------------------------------------------------------------------ 4. the annotator
    # Driving AnnotationApp's internals from outside its own run loop does not lay the control
    # sidebar out, so the annotator is captured as a real process instead: launch it, wait for the
    # window, grab it by title. That is the shipped UI, laid out by the app itself.
    written.append(capture_annotator(out_dir / "m3_app_annotator.png"))

    copy_to_report(written, path_of(cfg, "report"))
    print(f"[ok] {len(written)} app screenshots -> {out_dir} "
          f"(copies in {path_of(cfg, 'report') / 'figures'})")


def capture_annotator(path: Path, title: str = "SAM 2 Annotator", timeout_s: int = 180) -> Path:
    """Run the annotator as a subprocess and screenshot its window once it appears."""
    import ctypes
    import subprocess
    from ctypes import wintypes

    from PIL import ImageGrab

    root_dir = Path(__file__).resolve().parents[1]
    env = {**__import__("os").environ, "PYTHONPATH": str(root_dir / "src")}
    py = root_dir / ".venv" / "Scripts" / "python.exe"
    proc = subprocess.Popen(
        [str(py if py.exists() else sys.executable), "-m", "annotool.tool.annotate",
         "--mode", "sam", "--split", "dev", "--annotator", "uicapture", "--limit", "1"],
        cwd=str(root_dir), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    user32 = ctypes.windll.user32
    print(f"  waiting for the '{title}' window (SAM 2 is loading) ...")
    hwnd, deadline = 0, time.time() + timeout_s
    while time.time() < deadline:
        hwnd = user32.FindWindowW(None, title)
        if hwnd:
            break
        if proc.poll() is not None:
            raise RuntimeError("the annotator exited before its window appeared")
        time.sleep(0.5)
    if not hwnd:
        proc.terminate()
        raise TimeoutError(f"'{title}' did not appear within {timeout_s}s")

    time.sleep(2.5)                                    # let the first frame render
    user32.SetForegroundWindow(hwnd)
    user32.ShowWindow(hwnd, 3)                         # SW_MAXIMIZE
    time.sleep(1.5)

    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    sw = user32.GetSystemMetrics(0)
    sh = user32.GetSystemMetrics(1)
    box = (max(0, rect.left + PAD), max(0, rect.top + PAD),
           min(sw, rect.right - PAD), min(sh, rect.bottom - PAD))
    img = ImageGrab.grab(bbox=box)
    img.save(path)
    print(f"  [ok] {path.name}  {img.width}x{img.height}")

    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    # the capture run must not leave a session log behind; Windows may still hold the handle
    # briefly after terminate(), so retry rather than crashing on a screenshot that succeeded
    for attempt in range(6):
        leftovers = list((Path(root_dir) / "outputs" / "sessions").glob("uicapture_*"))
        if not leftovers:
            break
        for leftover in leftovers:
            try:
                leftover.unlink()
            except OSError:
                pass
        time.sleep(0.5)
    else:
        print("  [warn] could not remove the uicapture_* scratch logs; delete them manually")
    return path


if __name__ == "__main__":
    main()
