# Phase 2 — Milestone 2: Interactive Tool, Baselines & Preliminary Results

**Project 23 — Prompt-Driven Interactive Segmentation as a Dataset-Annotation Tool**
CSE 681 (F26) · Team D23 — Group 1 · Due **Week 6 (≈ 23 Nov 2026, confirm with instructor)** · Weight 35 %

This repository contains the team's **self-contained Milestone 2 snapshot** at the repository root. It does not depend on any other folder.

It contains everything from Phase 1 (same file names; all Phase 1 commands still work), plus:
- the interactive annotation tool (SAM 2 mode + manual polygon mode, timing logs, COCO export)
- the GrabCut baseline
- the simulated-click evaluation
- the timing pilot
- table and figure generation
- the M2 progress report

**Phase goal: reach the M1 MVP**, which has three parts:
1. a working click/box tool with COCO export;
2. SAM 2 vs GrabCut mIoU on ≥ 100 test images (the target is all 350);
3. a manual-vs-tool timing comparison on about 30 objects.

| Role | Student | Phase 2 work |
|---|---|---|
| A — Data & Baseline | Mina Mounir Fari Gendi (2501253) | GrabCut baseline, timing task file, timing pilot, baseline timing method |
| B — Model/Algorithm | Mohamed Emad ElDein Mahmoud Mohamed Hendy (2400045) | Interactive OpenCV tool (SAM/polygon modes, logging, RLE export, resume) |
| C — Evaluation & Integration | Ahmed Ayman Ahmed Ali Mohamed (2400005) | Simulated clicker, batch evaluation, tables/figures, timing analysis, M2 report |

**Quick start** (after the §2 setup):
1. Run the automated part: `powershell -ExecutionPolicy Bypass -File scripts\run_m2.ps1` (Linux/macOS: `bash scripts/run_m2.sh`).
2. Do the human timing sessions (§5).
3. Run `python -m annotool.eval.timing_analysis`, `python -m annotool.eval.make_figures` and `python -m annotool.eval.report_numbers`.
4. Compile `report/m2_progress.tex`.

See [README_M2_FILE_ASSIGNMENTS.md](README_M2_FILE_ASSIGNMENTS.md) for per-student ownership.

---

## 0. Deliverables and M2 rubric mapping

| # | Deliverable | Location | M2 rubric item (pts) |
|---|---|---|---|
| D1 | GrabCut + SAM 2 box / 1-click results with a plausibility check | `src/annotool/baselines/grabcut.py`, `outputs/tables/m2_main.*` | Baseline reproduction (20) |
| D2 | Interactive annotation tool, end to end | `src/annotool/tool/annotate.py` (+ `state.py`, `render.py`, `session_log.py`) | Core method (25) |
| D3 | Simulated-click evaluation (mIoU@k, NoC@85/90) | `src/annotool/eval/simulate_clicks.py`, `run_auto_eval.py` | Core method (25) |
| D4 | Main / NoC / latency / size tables, mIoU-vs-clicks curve, timing table + plot, 3 qualitative figures | `outputs/tables/`, `outputs/figures/` (copied to `report/`) | Preliminary results (20) |
| D5 | Fixed split and seeds, pinned environment, 46 unit tests, one-command pipeline | `configs/`, `requirements*.txt`, `tests/`, `scripts/run_m2.*` | Experimental rigor (15) |
| D6 | Explicit MVP status + deviations from M1 | `report/m2_progress.tex` §2, §5; `docs/evaluation_protocol.md` §7 | Progress vs plan (10) |
| D7 | M2 progress report on the course template | `report/m2_progress.tex`, `report/references.bib` | Report quality (10) |

---

## 1. Folder layout (`+` = new in Phase 2, `*` = extended)

```
repository-root/
├── README.md *                     requirements.txt *   pyproject.toml *   .gitignore *
├── configs/default.yaml *          # + paths, tool.feed_previous_logits, grabcut, eval, timing
├── scripts/
│   ├── check_env.py *              # also checks the timing task file
│   ├── download_coco_annotations.py   fetch_images.py   download_checkpoint.py
│   ├── run_phase1.ps1 / .sh        # Phase 1 pipeline (unchanged)
│   └── + run_m2.ps1 / + run_m2.sh  # Phase 2 automated pipeline
├── src/annotool/
│   ├── config.py   utils/download.py
│   ├── viz.py *                    # + draw_target, draw_polygon
│   ├── data/    make_subset.py   coco_io.py   + make_timing_tasks.py
│   ├── sam/     predictor.py     demo_inference.py
│   ├── + baselines/grabcut.py
│   ├── tool/    click_demo.py    + annotate.py  + state.py  + render.py  + session_log.py
│   └── eval/    metrics.py *     + simulate_clicks.py  + run_auto_eval.py  + make_tables.py
│                + make_figures.py  + timing_analysis.py  + report_utils.py  + report_numbers.py
├── tests/   test_metrics.py *  test_coco_io.py  test_make_subset.py  + test_simulate_clicks.py
│            + test_grabcut.py  + test_tool_state.py  + test_session_log.py  + test_timing_tasks.py
│            + test_tables.py  + test_report_numbers.py
├── docs/    evaluation_protocol.md *  ui_design.md *  + annotator_instructions.md
├── data/subset/                    # committed: Phase 1 files + timing_tasks.json
├── outputs/
│   ├── m1_demo/                    # Phase 1 demo results
│   ├── + auto_eval/test/           # per_instance.csv, embed_times.csv, done_images.txt, run_meta.json
│   ├── + sessions/                 # <annotator>_<mode>_<set>.jsonl + _results.json
│   ├── + tables/                   # m2_*.csv / .tex / summaries
│   └── + figures/                  # m2_*.png
└── report/
    ├── m1_proposal.tex  Milestone1_D23G1_Project23_Proposal.md   # kept from Phase 1
    ├── references.bib *            # shared bibliography (carried forward, + Boundary IoU)
    ├── + m2_progress.tex           # course M2 template, fully written; numbers/tables/figures are generated
    ├── + generated/m2_numbers.tex  # \res{...} macros written by eval/report_numbers.py
    ├── + tables/  + figures/       # copies written by make_tables / timing_analysis / make_figures
```

---

## 2. Setup on a fresh machine (no prior dependencies)

Identical to Phase 1. Phase 2 needs **no new packages**. It is repeated here so this folder stands alone.

Target: Windows 10/11 x64, 8-core CPU, 16 GB RAM, no GPU (Linux/macOS commands given alongside).
Disk ≈ 2.5 GB. Internet is required for every step.

### 2.1 System tools
**Windows (PowerShell).** `winget` is built into Windows 10 1809+ and Windows 11:
```powershell
winget install -e --id Python.Python.3.11
winget install -e --id Git.Git                            # sam2 is installed from GitHub
winget install -e --id Microsoft.VCRedist.2015+.x64       # C++ runtime for PyTorch/OpenCV
winget install -e --id MiKTeX.MiKTeX                      # LaTeX for the report (or Overleaf)
```
Reopen PowerShell, then:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
python --version ; git --version
```
Without winget, download the installers manually:
- Python 3.11: <https://www.python.org/downloads/release/python-3119/> (tick *Add python.exe to PATH*)
- Git: <https://git-scm.com/download/win>
- VC++ runtime: <https://aka.ms/vs/17/release/vc_redist.x64.exe>
- MiKTeX: <https://miktex.org/download>

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git libgl1 libglib2.0-0 \
     texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra
```
**macOS:** `brew install python@3.11 git` and `brew install --cask mactex-no-gui`, or use Overleaf.

### 2.2 Code, virtual environment, packages
```powershell
git clone <TEAM_REPO_URL> annotool ; cd annotool                         # Phase 2 files are at the repository root
python -m venv .venv
.\.venv\Scripts\Activate.ps1                       # Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
$env:SAM2_BUILD_CUDA = "0"                         # Linux/macOS: export SAM2_BUILD_CUDA=0
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip freeze > requirements.lock.txt       # commit; pin the sam2 commit in requirements.txt
```
What the less obvious parts do:
- **CPU torch first:** the CPU index avoids downloading the CUDA wheels.
- **`SAM2_BUILD_CUDA=0`:** skips SAM 2's optional CUDA extension, so no compiler is needed.
- **`--no-build-isolation`:** the `sam2` build reuses the CPU torch instead of fetching another one.
- **`-e .`:** makes the `annotool` package importable.

### 2.3 Verify
```powershell
python scripts/check_env.py      # packages [ok], OpenCV GUI backend present, data/model status
python -m pytest -q              # unit tests; they need neither data nor the SAM 2 model
```

### 2.4 Dependency inventory (everything this phase downloads)

| Dependency | Version | Purpose | How it is obtained |
|---|---|---|---|
| Python | 3.11 (3.10–3.12 OK) | runtime | §2.1 |
| Git | any recent | install `sam2` from GitHub | §2.1 |
| MS VC++ 2015–2022 x64 runtime | latest | PyTorch/OpenCV DLLs (Windows) | §2.1 |
| LaTeX (MiKTeX / TeX Live / MacTeX), or Overleaf | any | compile reports | §2.1. Packages: `geometry fontenc inputenc amsmath amssymb graphicx booktabs natbib hyperref enumitem xcolor caption` (MiKTeX installs missing ones on first compile) |
| torch / torchvision | 2.5.1 / 0.20.1 (CPU) | SAM 2 runtime | §2.2, `https://download.pytorch.org/whl/cpu` |
| SAM-2 (`sam2`) | GitHub `facebookresearch/sam2` (pinned commit) | frozen promptable segmentation model | §2.2 via `requirements.txt` |
| hydra-core, iopath | 1.3.2, 0.1.10 | SAM 2 config / checkpoint I/O | PyPI via `requirements.txt` |
| numpy, scipy, pandas | 1.26.4, 1.13.1, 2.2.3 | numerics, Wilcoxon test (`scipy.stats`), tables | PyPI |
| pycocotools | 2.0.8 | COCO API, mask ↔ RLE | PyPI |
| opencv-python | 4.10.0.84 | tool window, drawing, distance transform, **GrabCut** | PyPI. Must be the GUI build, **not** `-headless` |
| pillow, matplotlib | 10.4.0, 3.9.2 | image I/O, figures | PyPI |
| pyyaml, requests, tqdm, pytest | 6.0.2, 2.32.3, 4.66.5, 8.3.3 | config, downloads, progress bars, tests | PyPI |
| COCO 2017 annotations | `annotations_trainval2017.zip` (~241 MB); only `instances_val2017.json` is kept | rebuilding the subset | `python scripts/download_coco_annotations.py` from `http://images.cocodataset.org/annotations/annotations_trainval2017.zip` |
| COCO val2017 images | 400 selected JPEGs (~65 MB) | evaluation and annotation | `python scripts/fetch_images.py` (per-image `coco_url`) |
| SAM 2.1 Hiera-Tiny checkpoint | `sam2.1_hiera_tiny.pt` (~150 MB) | frozen weights | `python scripts/download_checkpoint.py` from `https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt` |

**Manual / offline fallback.** Download the three URLs in a browser and place the files here:
- `data/coco/annotations/instances_val2017.json`
- `data/coco/val2017_subset/<file_name>.jpg` (file names in `data/subset/manifest.csv`)
- `checkpoints/sam2.1_hiera_tiny.pt`

All scripts skip files that already exist.

**Licences:**
- COCO annotations: CC BY 4.0.
- COCO images: their individual Flickr licences (the `license_id` column) and the COCO Terms of Use. Images are not committed.
- SAM 2 code and weights: Apache-2.0.

### 2.5 Data and model
If the repository already contains `data/subset/` (committed in Phase 1), only the images and the checkpoint are needed:
```powershell
python scripts/fetch_images.py                 # 400 images
python scripts/download_checkpoint.py          # SAM 2.1 Hiera-Tiny
```
To rebuild the subset from scratch (gives identical files, seed 42):
```powershell
python scripts/download_coco_annotations.py
python -m annotool.data.make_subset
```

---

## 3. Automated evaluation: SAM 2 vs GrabCut (Students A + C)

```powershell
python -m annotool.eval.run_auto_eval --split test --limit-images 100   # MVP minimum first
python -m annotool.eval.run_auto_eval --split test                      # then all 350 (resumes)
python -m annotool.eval.make_tables  --split test
python -m annotool.eval.make_figures --split test                       # --no-qualitative skips SAM re-runs
```

**For each test image**, one timed SAM 2 embedding is computed. Then, for each selected instance:

| Method | Prompt | Implementation |
|---|---|---|
| `grabcut` | GT box padded 5 px, clipped | `cv2.grabCut`, `GC_INIT_WITH_RECT`, 5 iterations, `cv2.setRNGSeed(42)`; foreground = `GC_FGD ∪ GC_PR_FGD` |
| `sam_box` | GT box | SAM 2, single mask |
| `sam_clicks` | simulated clicks k = 1…20 | First click: GT distance-transform maximum, multimask output, best score kept. Click k: centre of the larger error region (FN → positive, FP → negative), passing all clicks + the previous best low-res logits, single mask. |

**Resuming:** results are appended image by image, and `done_images.txt` lists finished images. Re-running continues where the last run stopped. If the run settings differ from the stored `run_meta.json`, the run is refused, so results from different settings can't be mixed. Use `--out` to write to another folder.

**Ablation flags** (used fully in Phase 3): `--no-feed-logits`, `--max-clicks`, `--methods`, `--model`.

**Outputs:**

| File | Content |
|---|---|
| `outputs/auto_eval/test/per_instance.csv` | Long format: image_id, ann_id, category, area, size_bucket, method, k, iou, latency_s, ok, click_x / click_y / click_label |
| `outputs/tables/m2_main.{csv,tex}` | GrabCut, SAM 2 box, SAM 2 after 1/3/5 clicks: n, mIoU [95 % cluster-bootstrap CI over images], median IoU, % ≥ 0.85 / 0.90 |
| `outputs/tables/m2_noc.{csv,tex}` | NoC@85 / NoC@90 and failures (NoF) |
| `outputs/tables/m2_latency.{csv,tex}` | Embedding s/image, decoder ms/prompt, GrabCut s/object |
| `outputs/tables/m2_by_size.{csv,tex}`, `m2_by_category.csv` | Breakdowns by object size and category |
| `outputs/tables/m2_auto_summary.json` | Headline numbers for the abstract |
| `outputs/figures/m2_miou_vs_clicks.png`, `m2_iou_distribution.png` | Curve with 95 % band; IoU box plots |
| `outputs/figures/m2_qual_{gain,typical,failure}.png` | Image \| GT \| GrabCut \| SAM 2 box \| SAM 2 3 clicks |

`make_tables`, `make_figures` and `timing_analysis` also copy their `.tex` and `.png` files to `report/tables/` and `report/figures/`.

**Plausibility check for the report:**
- SAM 2 box ≥ SAM 2 1-click.
- The click curve rises and saturates.
- SAM 2 is clearly above GrabCut.
- The numbers are in the range reported for SAM/SAM 2 interactive evaluation; explain any gap (coarse COCO polygons, clicker details).

---

## 4. Interactive annotation tool (Student B)

```powershell
python -m annotool.tool.annotate --mode sam --split dev --annotator A1      # free annotation of a split
python -m annotool.tool.annotate --mode sam --set S1 --annotator A1         # timed task set (section 5)
python -m annotool.tool.annotate --mode polygon --set S2 --annotator A1
```

| Input | SAM mode | Polygon mode |
|---|---|---|
| Left click | positive point | add vertex |
| Right click | negative point | — |
| Left drag (> 5 px) | box (replaces the previous box) | — |
| `m` | cycle the 3 candidates of a single click | — |
| `u` / Backspace | undo the last prompt | remove the last vertex |
| `r` | reset | clear |
| `a` / Enter | accept → log + export | close polygon (≥ 3 vertices) → log + export |
| `s` | skip (logged) | skip |
| `p` | switch SAM ↔ polygon (free runs only) | switch back |
| `q` / Esc | save and quit (resume by re-running) | same |

**Behaviour:**
- A start screen waits for SPACE before the first object.
- For each object, the SAM 2 embedding is computed *before* it is shown; its time is logged as `t_embed_s`.
- The target is shown by a magenta crosshair at the GT interior point plus the category name. The GT mask is never shown.
- A single click without a box returns 3 candidates; any other prompt combination returns one mask.
- Corrective clicks do **not** yet reuse the previous logits (`tool.feed_previous_logits: false`). This is a documented deviation, added in Phase 3.

**Log:** `outputs/sessions/<annotator>_<mode>_<set>.jsonl` gets one line per object, flushed immediately. Each line holds:
- `annotator, mode, set, task_index, image_id, ann_id, category_id, model, image_h, image_w`
- `t_embed_s, t_interact_s, t_first_action_s, skipped`
- `n_pos, n_neg, n_box, n_vertices, n_undo, n_reset, n_cycle, n_predict, n_interactions, decoder_s`
- `mask_area, rle`

On exit, the tool also writes `<...>_results.json` in COCO results format, which pycocotools can score directly.

---

## 5. Timing pilot: manual polygon vs SAM 2 tool (Student A leads, all annotate)

1. **Create the task file** (once; commit it):
   ```powershell
   python -m annotool.data.make_timing_tasks
   ```
   It writes `data/subset/timing_tasks.json`:
   - **S1** and **S2**: 15 + 15 test objects, one per image, seed 42
   - **practice**: 5 dev objects
   - a counterbalanced **schedule**, printed on screen. Every annotator practises in both modes; then half label S1 manually and S2 with the tool, the other half the reverse, with the order also alternated. Nobody labels an object twice.
2. **Brief the annotators** with `docs/annotator_instructions.md`. Use the same laptop, screen and mouse for everyone if possible.
3. **Each annotator** runs their schedule in order. For example, A1:
   ```powershell
   python -m annotool.tool.annotate --annotator A1 --set practice --mode polygon
   python -m annotool.tool.annotate --annotator A1 --set practice --mode sam
   python -m annotool.tool.annotate --annotator A1 --set S1 --mode polygon
   python -m annotool.tool.annotate --annotator A1 --set S2 --mode sam
   ```
4. **Analyse:**
   ```powershell
   python -m annotool.eval.timing_analysis
   python -m annotool.eval.make_figures --split test --no-qualitative     # adds the timing box plot
   ```
   Practice and free runs are excluded. Each accepted mask is scored against GT. The outputs are:
   - `m2_timing.{csv,tex}`: per mode, n, mean (sd) and median time, interactions, mIoU; plus the COCO ~79 s reference
   - `m2_timing_summary.json`: speed-up = median manual / median tool with a 95 % bootstrap CI, a version including embedding time, and a paired Wilcoxon test over objects done in both modes
   - `m2_timing_objects.csv`
5. **Commit** `outputs/sessions/*.jsonl` (pseudonymous) so the numbers can be regenerated.
6. **Report limitations:** team members are not naive annotators, n is small, and the full counterbalanced study happens in Phase 3.

---

## 6. M2 report (all students)

`report/m2_progress.tex` is the course M2 template (instructions §6.2), fully written. It keeps all template sections and tables (`tab:prelim`, `fig:prelim`, `tab:tasks`) and adds:
- an AI-tool disclosure;
- an appendix with the detailed generated tables.

Its text uses three kinds of generated content, so **no number is typed by hand**:

| Content | Generated by | Included with |
|---|---|---|
| Every number and data-dependent sentence in the text: headline results, the three plausibility checks, curve/timing/qualitative descriptions, latency, machine, MVP status | `python -m annotool.eval.report_numbers` → `report/generated/m2_numbers.tex` | `\res{key}` |
| Detailed tables | `make_tables`, `timing_analysis` → `report/tables/*.tex` | `\gentable{name}` |
| Figures | `make_figures` → `report/figures/*.png` | `\genfigure{file}{width}` |

Sentences that state a direction ("faster" or "slower", "improves on" or "does not improve on", MVP "reached" or "not yet reached") are worded from the data, so the report stays honest whatever the results are. Any value whose input does not exist yet prints as a red `[key]`. `tests/test_report_numbers.py` checks that every `\res{...}` key used in the `.tex` file is actually produced.

Build order:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_m2.ps1     # auto-eval, tables, figures, numbers
# ... human timing sessions (section 5) ...
python -m annotool.eval.timing_analysis
python -m annotool.eval.make_figures --split test --no-qualitative
python -m annotool.eval.report_numbers --split test
cd report
pdflatex m2_progress.tex ; bibtex m2_progress ; pdflatex m2_progress.tex ; pdflatex m2_progress.tex
```
Overleaf alternative: upload `m2_progress.tex`, `references.bib`, and the folders `generated/`, `tables/` and `figures/`.

**Manual edits before submitting** (the only parts the scripts cannot know):
- Confirm the date in `\date{...}` (currently set to Week 6, 23 Nov 2026).
- Adjust the "completed" row of `tab:tasks` to what each student actually did.
- Add any further issue you met during the runs at the marked comment in §4 (Challenges).

---

## 7. Tests

`python -m pytest -q` runs these tests; none needs data, a checkpoint or a display:

| File | Covers |
|---|---|
| `test_metrics.py` | IoU, interior point, size bucket, summarize; noc, iou_at_k, bootstrap CIs |
| `test_coco_io.py`, `test_make_subset.py` | RLE and bbox helpers; subset determinism and filters |
| `test_simulate_clicks.py` | Click placement (first / FN / FP / perfect); click-loop protocol with a fake SAM |
| `test_grabcut.py` | Rectangle padding and clipping; segmentation of a synthetic disc (IoU > 0.9); determinism |
| `test_tool_state.py` | Multimask rule, box + undo, cycling, interaction counts, polygon rasterisation |
| `test_session_log.py` | Append, resume and COCO-results export |
| `test_timing_tasks.py` | Set sizes, disjointness, exclusion, counterbalanced schedule |
| `test_tables.py` | Table values (mIoU, NoC/NoF, latency, size) and LaTeX escaping |
| `test_report_numbers.py` | Every `\res{}` key in `m2_progress.tex` is generated; data-driven wording (faster/slower, improves/does not); MVP status; macro file format |

---

## 8. Completion checklist

- [ ] `pytest` passes; `scripts/run_m2.ps1` runs clean on a fresh clone
- [ ] `per_instance.csv` covers ≥ 100 test images (target 350) for grabcut, sam_box and sam_clicks
- [ ] `timing_tasks.json` committed; all 3 members completed their schedule; session logs committed
- [ ] `m2_*` tables and figures generated and copied into `report/`
- [ ] `report_numbers` run last; PDF compiled with no red `[key]` / `[missing ...]` marks; date, task table and challenges reviewed; MVP status reads "reached"
- [ ] `requirements.lock.txt` updated; tag `v2-m2`; PDF submitted

## 9. Troubleshooting

All Phase 1 issues and fixes apply; see the troubleshooting table in the Phase 1 README.

| Symptom | Fix |
|---|---|
| `holds a run with different settings` | You changed `--max-clicks`, `--methods`, the model or GrabCut settings. Use `--out outputs/auto_eval/<new>`, or delete the old folder deliberately. |
| Tool window does not open | OpenCV is the headless build. `python -m pip uninstall -y opencv-python-headless`, then `python -m pip install --force-reinstall opencv-python==4.10.0.84` |
| Tool feels slow between objects | Expected on CPU: one embedding per image (the time is shown on the loading screen and logged). It is not counted in `t_interact_s`. |
| Annotator closed the window by mistake | Re-run the same command; logged objects are skipped automatically. |
| `timing_tasks.json not found` | `python -m annotool.data.make_timing_tasks` |
| LaTeX shows red "missing tables/…" | Run `make_tables`, `timing_analysis` and `make_figures` first, then recompile. |
