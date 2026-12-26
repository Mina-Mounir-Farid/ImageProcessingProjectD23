# SAM 2 Interactive Annotation Tool (CSE 681 Project 23)

Offline desktop segmentation and dataset-annotation tool powered by frozen **SAM 2.1 Hiera-Tiny** (CPU), with a manual polygon baseline, COCO RLE export, full evaluation/ablation suite, CI, and Docker support. This is the short quickstart; the full project description is in `README.md`.

## 1. Local Setup (One Command)

> **Python 3.11 is required — not 3.10, 3.12 or 3.13.** The pinned `torch 2.5.1+cpu` and the SAM 2
> build against it are compiled per Python minor version. `setup` asks for 3.11 by name
> (`py -3.11` on Windows, `python3.11` elsewhere) and **refuses to fall back** to a newer
> interpreter; `run` stops with a clear message if `.venv` does not exist yet. Installing 3.11
> alongside your current Python is safe — see the README for the full matrix.

Checkpoints and COCO images are not stored in git; the setup script creates `.venv` (Python 3.11), installs CPU PyTorch 2.5.1 + pinned dependencies + SAM 2, and downloads `sam2.1_hiera_tiny.pt` plus the 400 COCO subset images. If Python 3.11 is missing, install it from https://www.python.org/downloads/release/python-3119/ (tick "py launcher"), or install [`uv`](https://docs.astral.sh/uv/) and setup will fetch 3.11 itself.

**Linux / macOS:**
```bash
./setup.sh                 # full setup + tiny checkpoint + 400 COCO images
./setup.sh --with-small    # also downloads sam2.1_hiera_small.pt (only needed for ablation A3)
./setup.sh --no-coco       # skip the COCO image download
```

**Windows (PowerShell), from the project folder:**
```powershell
.\setup.ps1
.\setup.ps1 -WithSmall
# If scripts are blocked:
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

## 2. Run

`run.sh` / `run.ps1` use `.venv` automatically and download the checkpoint or COCO images if missing.

| Task | Linux / macOS | Windows PowerShell |
|---|---|---|
| Annotator (choose SAM 2 or polygon on start screen) | `./run.sh tool` | `.\run.ps1 tool` |
| SAM 2 tool directly (skip start screen) | `./run.sh sam` | `.\run.ps1 sam` |
| Manual polygon tool | `./run.sh polygon` | `.\run.ps1 polygon` |
| All 161 unit & reproducibility tests | `./run.sh tests` | `.\run.ps1 tests` |
| Reproducibility check | `./run.sh verify` | `.\run.ps1 verify` |
| User-study session | `./run.sh study P1 sam S3` | `.\run.ps1 study P1 sam S3` |
| M3 automated benchmark (tables + figures) | `./run.sh bench` | `.\run.ps1 bench` |
| Ablations A1–A4 (tables + figures) | `./run.sh ablations` | `.\run.ps1 ablations` |
| Full Phase 3 pipeline (~30–60 min on CPU) | `./run.sh pipeline` | `.\run.ps1 pipeline` |

Extra arguments pass through directly, e.g. `./run.sh tool --mode sam --split test --annotator A1 --limit 5`.

**Windows shortcut:** Setup creates `SAM 2 Annotation Tool.lnk` in the project
folder and on the Desktop. It launches `annotool.cmd`, not a standalone executable.
Windows shortcuts store absolute paths, so after moving the project, first run
`annotool.cmd` from the new folder to refresh the project shortcut. To refresh the
Desktop shortcut too, run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\make_shortcut.ps1 -Desktop
```

The virtual environment may also need to be recreated on the new machine.

- **User study:** `./run.sh study <participant> <sam|polygon> <practice|S3|S4>` logs to `outputs/study_sessions/` (see `docs/study_session_commands.md` for counterbalanced participant order), then run `python -m annotool.eval.user_study_stats` inside `.venv` to generate study tables and figures.
- **Reproducibility:** `bash scripts/run_all.sh --verify-only` checks the environment, writes `outputs/env.txt`, runs all 161 tests, and verifies Phase 3 outputs. `requirements.lock.txt` is the frozen environment; earlier results live in `outputs/` and are copied to `report/`.

## 3. Interactive Controls

The `tool` command opens a start screen where you choose **SAM 2 assisted annotation** or **manual polygon drawing**. During annotation, the picture is shown beside a persistent control panel with buttons for accept, undo, reset, skip, help, fullscreen, and quit. The buttons are keyboard-focusable; the shortcuts below remain available. The window opens **full-screen** by default (`tool.fullscreen: true` in `configs/default.yaml`); press **`f`** to toggle to a `960×600` window.

| Input | SAM 2 mode | Polygon mode |
|---|---|---|
| Left click | Add positive point (`+pt`) | Add vertex |
| Right click | Add negative point (`-pt`) | — |
| Left drag | Draw bounding box | — |
| `m` | Cycle candidate masks | — |
| `u` / `Backspace` | Exact undo | Undo last vertex |
| `r` | Reset prompts | Clear polygon |
| `a` / `Enter` | Accept & save mask | Close polygon & accept |
| `s` | Skip object (with confirmation) | Skip object (with confirmation) |
| `h` / `?` | Toggle help overlay | Toggle help overlay |
| `f` | Toggle full-screen / `960×600` window | Toggle full-screen / `960×600` window |
| `q` / `Esc` | Save & quit (resumes next run) | Save & quit (resumes next run) |

If a mode is supplied explicitly (for example `--mode sam` in a timed study command), the start screen is skipped so the counterbalanced study schedule is preserved. To show the mode chooser from the module command, omit `--mode` and use a free split, such as `python -m annotool.tool.annotate --split dev --annotator user`.

## 4. Docker (`memad160/sam2-annotool:latest`)

`sam2.1_hiera_tiny.pt` is baked into the image. COCO images are not, so mount `data/coco` and `outputs` when running commands that need images.

```bash
docker pull memad160/sam2-annotool:latest

# Default command: run all 161 tests
docker run --rm memad160/sam2-annotool:latest

# Reproducibility check
docker run --rm memad160/sam2-annotool:latest bash scripts/run_all.sh --verify-only

# Headless benchmark on the test split
docker run --rm -v "$PWD/data/coco:/app/data/coco" -v "$PWD/outputs:/app/outputs" \
  memad160/sam2-annotool:latest bash run.sh bench
```

## 5. Capabilities / Stretch Goals

- **Dual annotation modes:** SAM 2 prompt-driven segmentation (positive/negative clicks, bounding boxes, multi-mask cycling) and manual polygon drawing.
- **Iterative refinement & exact undo:** feeds previous mask logits across clicks and restores exact prior mask state on undo.
- **Fast UX:** full-screen by default (`f` toggles windowed mode), background next-image embedding prefetching, help overlay (`h`/`?`), and skip confirmation (`s`).
- **Crash-safe logging & export:** logs per-object timing and prompts to JSONL, exports COCO RLE annotations, and auto-resumes where you left off.
- **Metrics & evaluation:** mIoU, Boundary IoU (BIoU), NoC@85/90, GrabCut baseline, morphological post-processing, ablations A1–A4, and user-study analysis.
- **Reproducibility:** 161 automated tests, pinned dependencies, GitHub Actions CI (conditional Docker rebuild), and prebuilt CPU Docker image (`memad160/sam2-annotool:latest`).
- **Full-screen desktop mode with instant toggle:** opens full-screen by default (`tool.fullscreen: true`), with `f` toggling cleanly to a `960×600` window and back.
- **UX polish & zero-wait transitions:** background next-image embedding prefetching, in-tool keyboard-shortcut help overlay (`h`/`?`), and skip confirmation (`s`).
- **GitHub Actions CI (`.github/workflows/ci.yml`):** runs all 161 tests on every push to any branch and on pull requests, and conditionally rebuilds/pushes the Docker image only when image-affecting files change.
- **Public Docker image (`memad160/sam2-annotool:latest`):** prebuilt Python 3.11 CPU image on Docker Hub with PyTorch, SAM 2, and `sam2.1_hiera_tiny.pt` baked in for out-of-the-box reproducible runs.
- **One-command cross-platform setup & runners:** `setup.ps1`/`setup.sh` and `run.ps1`/`run.sh` with automatic `.venv` management and native Windows 10/11 compatibility.