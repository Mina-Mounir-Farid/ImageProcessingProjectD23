"""Tests for the graphical launcher and its hand-off to the annotator.

These run headless: they exercise the pure logic (schedule reading, per-block progress, step
ordering) and the Tk-root rule that the annotator must follow, without opening a window.
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from annotool.config import ROOT
from annotool.data.coco_io import mask_to_rle
from annotool.tool.launcher import block_progress, load_schedule
from annotool.tool.session_log import SessionLogger, session_stem
from annotool.tool.state import POLYGON, SAM


# --------------------------------------------------------------------------- schedule
def test_schedule_is_read_from_the_committed_task_file():
    schedule, sizes = load_schedule()
    if not schedule:
        pytest.skip("data/subset/study_tasks.json not generated")
    assert set(sizes) == {"practice", "S3", "S4"}
    for participant, steps in schedule.items():
        assert participant.startswith("P")
        # every participant practises in both modes, then does one timed block per mode
        assert [s for s, _ in steps[:2]] == ["practice", "practice"]
        assert {m for _, m in steps[:2]} == {SAM, POLYGON}
        timed = steps[2:]
        assert {s for s, _ in timed} == {"S3", "S4"}, "both timed sets must be covered"
        assert {m for _, m in timed} == {SAM, POLYGON}, "one set per mode, never the same mode twice"


def test_schedule_missing_file_is_not_an_error(tmp_path):
    assert load_schedule(tmp_path / "nope.json") == ({}, {})


# --------------------------------------------------------------------------- progress
def _log(dirpath, participant, mode, task_set, n):
    m = np.zeros((4, 4), bool)
    m[1:3, 1:3] = True
    with SessionLogger(dirpath / f"{session_stem(participant, mode, task_set)}.jsonl") as log:
        for i in range(n):
            log.write({"mode": mode, "annotator": participant, "set": task_set, "ann_id": i,
                       "image_id": 1, "category_id": 1, "skipped": False, "rle": mask_to_rle(m)})


def test_block_progress_counts_only_the_matching_block(tmp_path):
    _log(tmp_path, "P1", POLYGON, "S3", 7)
    _log(tmp_path, "P1", SAM, "S4", 3)
    _log(tmp_path, "P2", POLYGON, "S3", 21)

    assert block_progress(tmp_path, "P1", "S3", POLYGON, 21) == (7, 21)
    assert block_progress(tmp_path, "P1", "S4", SAM, 22) == (3, 22)
    assert block_progress(tmp_path, "P2", "S3", POLYGON, 21) == (21, 21)
    # a block nobody has run, and a participant/mode that does not match an existing log
    assert block_progress(tmp_path, "P3", "S3", POLYGON, 21) == (0, 21)
    assert block_progress(tmp_path, "P1", "S3", SAM, 21) == (0, 21)


def test_next_block_is_the_first_incomplete_one_in_schedule_order(tmp_path):
    """The launcher offers exactly one Start button, on the first unfinished block."""
    schedule, sizes = load_schedule()
    if not schedule:
        pytest.skip("data/subset/study_tasks.json not generated")
    steps = schedule["P1"]

    def next_index():
        for i, (task_set, mode) in enumerate(steps):
            done, total = block_progress(tmp_path, "P1", task_set, mode, sizes.get(task_set, 0))
            if done < total:
                return i
        return None

    assert next_index() == 0
    for i, (task_set, mode) in enumerate(steps):
        _log(tmp_path, "P1", mode, task_set, sizes[task_set])
        assert next_index() == (i + 1 if i + 1 < len(steps) else None)


def test_a_partially_finished_block_is_still_the_next_one(tmp_path):
    schedule, sizes = load_schedule()
    if not schedule:
        pytest.skip("data/subset/study_tasks.json not generated")
    task_set, mode = schedule["P1"][0]
    _log(tmp_path, "P1", mode, task_set, sizes[task_set] - 1)
    done, total = block_progress(tmp_path, "P1", task_set, mode, sizes[task_set])
    assert done == total - 1, "an interrupted block must report as resumable, not finished"


# --------------------------------------------------------------------------- Tk root rule
def test_annotator_attaches_to_an_existing_tk_root_instead_of_creating_a_second():
    """Regression: two tkinter.Tk instances in one process break image handles and teardown.

    The launcher owns the root, so AnnotationApp must build a Toplevel when one already exists.
    """
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    try:
        import inspect

        from annotool.tool.annotate import AnnotationApp

        src = inspect.getsource(AnnotationApp._build_window)
        assert "Toplevel" in src, "annotator must reuse an existing Tk root"
        assert "_default_root" in src, "annotator must detect an existing Tk root"
        # and the standalone path must still be able to own a root
        assert "tk.Tk()" in src
    finally:
        root.destroy()


def test_destroy_window_releases_the_image_handle():
    import inspect

    from annotool.tool.annotate import AnnotationApp

    src = inspect.getsource(AnnotationApp._destroy_window)
    assert "_photo = None" in src, "the PhotoImage must be dropped with its interpreter"


# --------------------------------------------------------------------------- wiring
def test_run_scripts_expose_the_launcher():
    ps1 = (ROOT / "run.ps1").read_text(encoding="utf-8")
    sh = (ROOT / "run.sh").read_text(encoding="utf-8")
    for text, name in ((ps1, "run.ps1"), (sh, "run.sh")):
        assert "annotool.tool.launcher" in text, f"{name} does not launch the menu"
        assert "menu" in text, f"{name} has no menu command"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows shortcut integration")
def test_shortcut_is_refreshed_after_project_is_moved(tmp_path):
    original = tmp_path / "original project"
    moved = tmp_path / "moved project"
    (original / "scripts").mkdir(parents=True)
    (original / "assets").mkdir()
    shutil.copy2(ROOT / "annotool.cmd", original / "annotool.cmd")
    shutil.copy2(ROOT / "scripts" / "make_shortcut.ps1", original / "scripts")
    shutil.copy2(ROOT / "assets" / "annotool.ico", original / "assets")
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(original / ".venv")],
        check=True, timeout=60,
    )
    module = original / "src" / "annotool" / "tool"
    module.mkdir(parents=True)
    (module / "launcher.py").write_text(
        "from pathlib import Path\n"
        "p = Path('launched.txt')\n"
        "with p.open('a') as f: f.write('launched\\n')\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(original / "scripts" / "make_shortcut.ps1")],
        check=True, timeout=30, stdout=subprocess.DEVNULL,
    )
    shutil.move(str(original), str(moved))
    subprocess.run(
        ["cmd.exe", "/d", "/c", str(moved / "annotool.cmd")],
        check=True, timeout=30, stdout=subprocess.DEVNULL,
    )

    shortcut = moved / "SAM 2 Annotation Tool.lnk"
    env = {**os.environ, "TEST_SHORTCUT": str(shortcut)}
    target = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command",
         "(New-Object -ComObject WScript.Shell).CreateShortcut($env:TEST_SHORTCUT).TargetPath"],
        text=True, env=env, timeout=30,
    ).strip()
    assert os.path.normcase(target) == os.path.normcase(str(moved / "annotool.cmd"))

    subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Start-Process -FilePath $env:TEST_SHORTCUT"],
        env=env, check=True, timeout=30,
    )
    marker = moved / "launched.txt"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if marker.exists() and len(marker.read_text().splitlines()) >= 2:
            break
        time.sleep(0.1)
    assert marker.exists() and len(marker.read_text().splitlines()) == 2


def test_icon_exists_and_is_multi_size():
    ico = ROOT / "assets" / "annotool.ico"
    if not ico.exists():
        pytest.skip("icon not generated (python scripts/make_icon.py)")
    Image = pytest.importorskip("PIL.Image")
    with Image.open(ico) as img:
        sizes = {s for s in img.info.get("sizes", set())}
    assert (16, 16) in sizes and (256, 256) in sizes, f"icon sizes: {sorted(sizes)}"


def test_study_tasks_file_matches_the_launcher_expectations():
    """The launcher reads schedule/sets straight from the task file; keep that contract."""
    path = ROOT / "data" / "subset" / "study_tasks.json"
    if not path.exists():
        pytest.skip("study_tasks.json not generated")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert "schedule" in doc and "sets" in doc
    for participant, steps in doc["schedule"].items():
        for task_set, mode in steps:
            assert task_set in doc["sets"], f"{participant}: unknown set {task_set}"
            assert mode in (SAM, POLYGON), f"{participant}: unknown mode {mode}"


# --------------------------------------------------------------------------- Python 3.11 guard
def test_setup_scripts_require_python_311_by_name():
    """Setup must ask for 3.11 explicitly and refuse to fall back to a newer interpreter."""
    ps1 = (ROOT / "setup.ps1").read_text(encoding="utf-8")
    sh = (ROOT / "setup.sh").read_text(encoding="utf-8")
    assert "py -3.11" in ps1, "Windows setup must select 3.11 via the py launcher"
    assert "python3.11" in sh, "POSIX setup must select python3.11 by name"
    for text, name in ((ps1, "setup.ps1"), (sh, "setup.sh")):
        assert "--python 3.11" in text, f"{name} should offer the uv fallback"
        assert "3.11 not found" in text, f"{name} must fail loudly when 3.11 is absent"


def test_run_scripts_refuse_to_guess_an_interpreter_without_a_venv():
    """Regression: run.* silently used any python on PATH, so a missing .venv surfaced as
    'No module named torch' instead of 'run setup first'."""
    ps1 = (ROOT / "run.ps1").read_text(encoding="utf-8")
    sh = (ROOT / "run.sh").read_text(encoding="utf-8")
    for text, name in ((ps1, "run.ps1"), (sh, "run.sh")):
        assert "No .venv found" in text, f"{name} must say the venv is missing"
        assert "3.11" in text, f"{name} must name the required Python version"
        assert "exit 1" in text, f"{name} must exit non-zero instead of continuing"


def test_readme_documents_the_python_version_requirement():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Python 3.11 is required" in readme
    assert "3.12" in readme and "3.13" in readme, "say which versions do NOT work"
    assert "py -3.11" in readme, "tell Windows users how to verify"
    assert "uv" in readme, "mention the no-admin route"
