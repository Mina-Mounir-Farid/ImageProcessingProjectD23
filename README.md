# SAM 2 Interactive Annotation Tool

**CSE 681 — Digital Image & Video Processing · Catalogue Project 23 · Team D23-G1**

An offline, **CPU-only** desktop tool that turns clicks and boxes into instance masks using a
**frozen SAM 2.1 Hiera-Tiny** checkpoint, with a manual-polygon baseline in the same window, COCO
RLE export, a full evaluation and ablation suite, a human timing study, CI and Docker.

> **Nothing is trained.** SAM 2.1 is used exactly as released by Meta; we change prompts and
> post-processing, never weights.

| | |
|---|---|
| **Authors** | Mina Mounir Farid Gendi (2501253) · Mohamed Emad ElDein Mahmoud Mohamed Hendy (2400045) · Ahmed Ayman Ahmed Ali Mohamed (2400005) |
| **Report** | [`report/m3_final.pdf`](report/m3_final.pdf) · [`report/m3_final.tex`](report/m3_final.tex) |
| **Slides** | [`presentation/slides.pdf`](presentation/slides.pdf) |
| **Backup demo** | [`presentation/demo_video_link.txt`](presentation/demo_video_link.txt) |
| **Quickstart** | [`QUICKSTART.md`](QUICKSTART.md) (commands only) |
| **Docker** | `memad160/sam2-annotool:latest` |

---

## 1. The question

Drawing pixel-accurate instance masks by hand is the dominant cost of building a segmentation
dataset — COCO reports roughly **79 s of human time per instance**. This project asks a narrow,
empirical question:

> *Take a frozen, small SAM 2 checkpoint. Build the simplest useful annotation tool around it on a
> laptop CPU. How good are the masks, and how much human time does it actually save?*

Both halves matter: great masks behind a slow wait are useless, and so are fast masks that have to
be redrawn.

## 2. Headline results

Measured on the full test split of our COCO val2017 subset — **350 images, 828 instances**, 95 %
cluster-bootstrap CIs over images. Full tables: [`outputs/tables/`](outputs/tables/).

| Method | mIoU [95 % CI] | Boundary IoU | IoU ≥ 0.85 | Median latency |
|---|---|---|---|---|
| GrabCut (same box) | 0.515 [0.489, 0.539] | 0.343 | 17.4 % | 501 ms |
| **SAM 2 (box)** | **0.828 [0.818, 0.838]** | 0.681 | 57.5 % | 26 ms |
| SAM 2 (1 click) | 0.600 [0.578, 0.622] | 0.482 | 31.2 % | 23 ms |
| SAM 2 (3 clicks) | 0.838 [0.826, 0.848] | 0.695 | 62.4 % | 76 ms |
| **SAM 2 (5 clicks)** | **0.882 [0.876, 0.889]** | 0.750 | 75.0 % | 130 ms |
| SAM 2 (20 clicks) | 0.918 [0.914, 0.922] | 0.813 | 91.2 % | 538 ms |

- **NoC@85 = 4.58** clicks (6.8 % of instances never reach it); **NoC@90 = 8.23** (23.4 % never).
  Going from "good" to "almost exact" roughly *doubles* the click budget.
- **Human effort, measured twice on disjoint object sets** — the second is an independent
  replication, not a re-measurement (the two studies share no image):

  | | M2 pilot (S1/S2, seed 42) | **M3 study (S3/S4, seed 43)** |
  |---|---|---|
  | Annotators | 3 (team members) | **4** — perfectly counterbalanced |
  | Timed objects | 90 | **172** (86 per mode) |
  | Median manual | 19.8 s | 21.2 s |
  | Median tool | 3.9 s | 6.8 s |
  | **Speed-up** | 5.05× [3.22, 9.01] | **3.13×** [2.76, 3.58] |
  | Interactions/object | 19.3 → 1.0 | 22.0 → 1.9 |
  | mIoU manual / tool | 0.610 / 0.669 | 0.640 / **0.710** |
  | SUS (tool) | — | **81.9** (range 80.0–87.5) |

  The M3 study is the one to quote: four annotators, every (set × mode) cell covered twice, two
  starting in each mode. Paired by object across modes, *p* = 2.3 × 10⁻¹³ (n = 43); paired by
  participant it is underpowered (*p* = 0.125, n = 4), and both are reported.

  **Why the pilot's 5.05× is larger:** the two studies measure different *interaction styles*. The
  pilot was driven by one click per object; the M3 participants used 1.78 prompts with 52 % of
  objects prompted by a box — what ablation A1 recommends. A box costs more human time than a click,
  so the time advantage narrows while mask quality rises. We headline the **smaller** number because
  it reflects how the tool is meant to be used.
- **Mask quality vs COCO**: the tool **exceeds** careful manual redrawing in both studies. The
  manual figure is the *ceiling* of this crowd-sourced ground truth, not a failure — a careful human
  does not reproduce COCO's own polygon.
- **Simulated vs real effort** (86/86 objects matched): at the same prompt budget our participants
  reached 0.710 mIoU against the simulator's **0.751** — the simulator is **ahead by 0.040, and the
  paired test resolves it** (*p* = 0.012). We report this because it runs against what we expected.
  The simulator is handed the ground-truth error region at every step, which no annotator can be, so
  **the NoC figures are a lower bound on human effort rather than an estimate of it**. The gap is
  small enough (a fifth of ablation A2's +0.180) that the simulated protocol stays useful — but it
  is optimistic, measurably so.

### Findings worth naming

1. **The bottleneck is the image, not the prompt.** A prompt costs **41 ms** in the decoder; a new
   image costs **0.80 s** to embed on CPU. Prompting is interactive, changing image is not — hence
   embedding cache + background prefetch + keeping the Tiny checkpoint.
2. **Report Boundary IoU.** It is uniformly lower than mask IoU (0.681 vs 0.828 at the box prompt)
   and *disagrees in sign with it as object size grows*: large objects have big easy interiors and
   long hard contours. Mask IoU alone systematically oversells an annotation tool.
3. **The model's confidence ranking is the weak link** (ablation A2). The right mask is usually
   already among the three candidates — **+0.180 mIoU** separates the model's pick from an oracle
   pick of the *same three*, and they agree only 55.3 % of the time. That is what the `m` key buys.
4. **Classical post-processing does not transfer** (ablation A4, a negative result). Hole filling
   alone helps (+0.0058 mIoU, +0.0182 BIoU), but keeping only the largest connected component hurts
   (−0.0182) because COCO instances are split by occluders — so the **full
   open→close→fill→largest-component pipeline *lowers* mIoU (−0.0135)** and ships **disabled**.
   SAM 2's errors are *semantic* (part vs whole), and morphology cannot fix those.
5. **A bigger checkpoint is not worth it here** (A3). Hiera-Small wins on every prompt by
   **+0.011 mIoU** — inside the confidence intervals — for 610 ms vs 573 ms per image. The wait is
   what a human feels, so Tiny stays default.

---

## 3. Setup

### ⚠️ Python 3.11 is required — not 3.10, not 3.12, not 3.13

This is a hard requirement, not a recommendation. The environment is pinned to **torch 2.5.1+cpu**
and a **SAM 2 built against it**; those wheels are compiled per Python minor version, so any other
interpreter fails to resolve or fails at import. Both `setup` and `run` enforce it.

| Situation | What happens |
|---|---|
| Python 3.11 present | ✅ works |
| **No Python at all** | ❌ `setup` stops: `Python 3.11 not found. Install it from https://www.python.org/downloads/ (tick 'py launcher') and re-run.` |
| **Only a newer Python** (3.12 / 3.13 / …) | ❌ same error — setup will **not** silently use it |
| 3.11 present *plus* others | ✅ works: setup asks for 3.11 explicitly via `py -3.11` (Windows) or `python3.11` (Linux/macOS) |
| Running `run.*` **before** `setup` | ❌ stops with *"No .venv found … Run setup first"*, and tells you if the Python on your PATH is the wrong version |

**Installing 3.11 does not disturb your existing Python.** Windows installs live side by side and
setup selects 3.11 by name through the `py` launcher — so you can keep 3.12/3.13 as your default.

- **Windows:** [Python 3.11.9](https://www.python.org/downloads/release/python-3119/) — tick
  **"Add python.exe to PATH"** and **"py launcher"** during install. Verify with `py -3.11 --version`.
- **Linux/macOS:** `python3.11` on PATH (e.g. `sudo apt install python3.11 python3.11-venv`, or
  `brew install python@3.11`). Verify with `python3.11 --version`.
- **Either, no admin rights:** install [`uv`](https://docs.astral.sh/uv/) and setup will use
  `uv venv --python 3.11`, which fetches the right interpreter for you.

### Running setup

Checkpoints and COCO images are **not** in git. `setup` creates `.venv` (Python 3.11), installs CPU
PyTorch 2.5.1 + pinned dependencies + SAM 2, and downloads `sam2.1_hiera_tiny.pt` plus the 400-image
COCO subset.

**Windows (PowerShell), from the project folder:**
```powershell
.\setup.ps1
.\setup.ps1 -WithSmall                       # also fetch Hiera-Small (only needed for ablation A3)
powershell -ExecutionPolicy Bypass -File .\setup.ps1     # if scripts are blocked
```

**Linux / macOS:**
```bash
./setup.sh
./setup.sh --with-small
./setup.sh --no-coco                         # skip the COCO image download
```

> **Moving the project between machines?** A `.venv` is not portable — it records an absolute path
> to the interpreter that built it. Either re-run `setup`, or repoint `home` / `executable` in
> `.venv/pyvenv.cfg` at a local Python **3.11.9** install.

## 4. Run

`run.ps1` / `run.sh` use `.venv` automatically and fetch the checkpoint or images if missing.

| Task | Windows PowerShell | Linux / macOS |
|---|---|---|
| Annotator (mode chooser on start) | `.\run.ps1 tool` | `./run.sh tool` |
| SAM 2 tool directly | `.\run.ps1 sam` | `./run.sh sam` |
| Manual polygon tool | `.\run.ps1 polygon` | `./run.sh polygon` |
| Full test suite | `.\run.ps1 tests` | `./run.sh tests` |
| **Reproducibility check** | `.\run.ps1 verify` | `./run.sh verify` |
| User-study session | `.\run.ps1 study P1 sam S3` | `./run.sh study P1 sam S3` |
| M3 benchmark (tables + figures) | `.\run.ps1 bench` | `./run.sh bench` |
| Ablations A1–A4 | `.\run.ps1 ablations` | `./run.sh ablations` |
| Full Phase 3 pipeline (~30–60 min CPU) | `.\run.ps1 pipeline` | `./run.sh pipeline` |

Extra arguments pass straight through: `.\run.ps1 tool --mode sam --split test --annotator A1 --limit 5`.

### Interactive controls

The window opens **full-screen** (`tool.fullscreen: true`); press **`f`** for a 960×600 window. The
target object is marked with a magenta crosshair and its category — **the ground truth is never
shown.**

| Input | SAM 2 mode | Polygon mode |
|---|---|---|
| Left click | positive point | add vertex |
| Right click | negative point | — |
| Left drag (>5 px) | draw a box | — |
| `m` | cycle the 3 candidate masks | — |
| `u` / Backspace | **exact** undo (restores prior mask) | undo last vertex |
| `r` | reset prompts | clear polygon |
| `a` / Enter | accept & save mask | close polygon & accept |
| `s` | skip (with confirmation) | skip (with confirmation) |
| `h` / `?` | toggle help overlay | toggle help overlay |
| `f` | full-screen ⇄ windowed | full-screen ⇄ windowed |
| `q` / Esc | save & quit (resumes next run) | save & quit (resumes next run) |

Passing `--mode` explicitly skips the chooser, so a timed study command cannot accidentally change
the counterbalanced schedule.

## 5. Data, licence and ethics

Full statement: **[`docs/DATASET.md`](docs/DATASET.md)**. Summary:

- **COCO val2017**, evaluation only — deliberately not `train2017`, so we do not score the frozen
  checkpoint on material it may have been fitted to.
- **Subset (seed 42, scripted):** `iscrowd = 0`, area ≥ 32², 400 images × ≤ 3 instances →
  50 dev / **350 test (828 instances)**. No COCO-*small* objects by construction, so these are **not
  whole-COCO numbers**.
- **Licences:** COCO annotations CC BY 4.0; images carry **per-image Flickr licences** and are
  *not redistributed* — only identifier lists and our own derived results are committed. SAM 2.1
  checkpoints are Apache-2.0 and downloaded, not committed.
- **Ethics:** written informed consent, pseudonymous ids only, no names/e-mail/audio/video in study
  data, no person-attribute analysis on COCO imagery. See §5 of `docs/DATASET.md`.

**Never commit:** `.venv/`, `data/coco/`, `checkpoints/*.pt`, signed consent forms, participant
names or any ID↔name mapping.

## 6. Human study

Protocol [`docs/user_study_protocol.md`](docs/user_study_protocol.md) · exact per-participant
commands [`docs/study_session_commands.md`](docs/study_session_commands.md) · consent
[`docs/consent_form.md`](docs/consent_form.md) · questionnaire
[`docs/sus_questionnaire.md`](docs/sus_questionnaire.md).

Within-subjects and counterbalanced on the **seed-43** sets S3 (21 objects) and S4 (22), which share
no image with each other or with the M2 pilot. Everyone practises in **both** modes first.

| Participant | Block 1 | Block 2 | Status |
|---|---|---|---|
| P1 | S3 polygon | S4 sam | ✅ 21 + 22 objects · SUS 87.5 |
| P2 | S3 sam | S4 polygon | ✅ 21 + 22 objects · SUS 80.0 |
| P3 | S4 polygon | S3 sam | ✅ 21 + 22 objects · SUS 80.0 |
| P4 | S4 sam | S3 polygon | ✅ 21 + 22 objects · SUS 80.0 |

**Complete.** Four is the only perfectly counterbalanced size for this design: each (set × mode)
cell is covered exactly twice and two participants start in each mode, so mode is confounded neither
with the object set nor with the order.

**One person is one participant.** What four non-randomly-sampled annotators still cannot support is
a population claim — read the speed-up as an order of magnitude, not a point estimate. Sessions that
were voided, and why, are recorded in [`docs/study_deviations.md`](docs/study_deviations.md) before
their replacements were run.

```powershell
.\run.ps1 study P1 polygon practice
.\run.ps1 study P1 sam practice
.\run.ps1 study P1 polygon S3
.\run.ps1 study P1 sam S4
```

Then one row per participant in `outputs/study_sessions/sus.csv` (copy `sus_template.csv`), and:

```powershell
.\run.ps1 python -m annotool.eval.user_study_stats --sessions outputs/study_sessions --sus outputs/study_sessions/sus.csv
.\run.ps1 python -m annotool.eval.report_numbers_m3     # refresh the report macros
```

> `outputs/study_sessions/pipeline_demo/` is a **dry run of the analysis pipeline** computed from the
> M2 pilot logs. It proves the analysis path works end to end; it is **not participant data** and is
> reported nowhere as such. Practice rows and the M2 pilot are never pooled into the M3 study.

## 7. Reproducing the results and the report

```powershell
.\run.ps1 verify        # check environment, write outputs/env.txt, run all tests, verify artefacts
.\run.ps1 pipeline      # regenerate every Phase 3 table and figure from scratch
```

`verify` also checks that each `outputs/tables/m3_*.tex` matches its `report/tables/` copy **byte for
byte**, so the report can never quote a stale table.

To rebuild the PDFs:

```powershell
.\run.ps1 python -m annotool.eval.report_numbers_m3      # -> report/generated/m3_numbers.tex
cd report      ; pdflatex m3_final ; bibtex m3_final ; pdflatex m3_final ; pdflatex m3_final
cd ..\presentation ; pdflatex slides ; pdflatex slides
```

**Every number in the running text of the report and the slides is a generated macro**
(`\res{key}`) computed from the committed outputs — nothing is transcribed by hand, the paper and
the talk read the *same* macro file so they cannot drift, and a value whose input is missing prints
in red rather than silently going stale. `tests/test_report_numbers_m3.py` fails the build if either
document uses a key that is not generated.

Reproducibility guarantees: fixed seeds (42; 43 for study tasks) · pinned
`requirements.lock.txt` · `outputs/env.txt` records versions, CPU and SHA-256 of the config, both
task files and the checkpoint · one-command cross-platform setup/run · GitHub Actions CI on every
push · public CPU Docker image.

## 8. Docker

`sam2.1_hiera_tiny.pt` is baked in. COCO images are not, so mount `data/coco` and `outputs` for
commands that need images.

```bash
docker pull memad160/sam2-annotool:latest
docker run --rm memad160/sam2-annotool:latest                                   # default: run the tests
docker run --rm memad160/sam2-annotool:latest bash scripts/run_all.sh --verify-only
docker run --rm -v "$PWD/data/coco:/app/data/coco" -v "$PWD/outputs:/app/outputs" \
  memad160/sam2-annotool:latest bash run.sh bench
```

## 9. Repository layout

```
src/annotool/
  sam/         predictor (embedding cache + timing), background prefetch, stock-settings demo
  tool/        OpenCV annotator: state machine, rendering, crash-safe JSONL logging
  eval/        metrics (incl. Boundary IoU), click simulator, benchmark runner,
               ablations, tables, figures, user-study stats, generated report numbers
  data/        COCO I/O, subset selection, timing/study task generation
  baselines/   GrabCut
  postprocess.py   morphological clean-up (disabled by default — see ablation A4)
tests/         automated tests; need neither the data nor the model
scripts/       setup helpers, env report, one-command pipeline (run_all.ps1 / .sh)
configs/       default.yaml — A owns study/data, B owns tool, C owns eval settings
docs/          DATASET.md, protocols, consent, questionnaire, UI design, stock-demo comparison
report/        m3_final.tex/.pdf (+ m1, m2), generated/, tables/, figures/
presentation/  slides.tex/.pdf, demo_video_link.txt
outputs/       all committed results: auto_eval_m3/, ablations/, tables/, figures/, sessions/
```

## 10. Limitations

Stated in full in §7 of the report. In short: COCO polygons are coarse and cap the metric (a careful
human reaches only 0.610 mIoU against them, so part of every residual error is annotation noise);
this is a 350-image subset with no COCO-small objects, not a benchmark; the human evidence is a
**pilot with team members who already knew the tool**, and the counterbalanced study with external
annotators is the outstanding item; simulated clicks always know the true error region, so simulated
NoC is a *lower bound* on human effort; and we quote **no number** against Meta's hosted SAM 2 demo,
because it would confound checkpoint, hardware and interface — see
[`docs/stock_demo_comparison.md`](docs/stock_demo_comparison.md) for what was and was not measurable.

## 11. Individual contributions

Each author has verified their own row and the other two.

- **Mina Mounir Farid Gendi (A)** — GrabCut baseline; COCO subset selection; dataset/licence/ethics
  documentation; both human task files and the disjointness guarantee; study protocol, consent form,
  questionnaire, annotator instructions and command sheet; organisation of the pilot and the M3
  study; **ablation A4** (morphology) results and interpretation; environment/dependency inventory.
- **Mohamed Emad ElDein Mahmoud Mohamed Hendy (B)** — SAM 2 session wrapper and embedding prefetch;
  the interactive tool (both modes, rendering, state machine with exact undo, crash-safe logging,
  RLE export, resume, full-screen, help overlay); previous-logit refinement; morphology
  implementation; **ablations A1 and A2** and their interpretation; cross-platform setup/run
  wrappers and Docker; UI documentation and the live demo.
- **Ahmed Ayman Ahmed Ali Mohamed (C)** — metrics including Boundary IoU; simulated clicker;
  resumable batch evaluation on the full test split; all tables, figures and bootstrap CIs; NoC/NoF
  and size/category breakdowns; ablation runner and **ablation A3**; timing and user-study
  statistics; reproducibility dashboard, CI and the generated-numbers machinery; assembly and
  compilation of the report and slides.

## 12. AI-tool usage disclosure

An AI coding assistant was used to scaffold boilerplate. **It ran no experiment and produced no
result reported here.** All experiments were executed by the team on the team's own hardware; every
number in the report is generated by script from the committed outputs and was checked against the
source tables by the authors. SAM 2.1 is used as a frozen pretrained checkpoint released by Meta and
is cited as such. No AI tool generated, completed, imputed or modified any measurement, session log
or questionnaire response.

## 13. Citations

- Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014.
- Ravi et al. *SAM 2: Segment Anything in Images and Videos.* 2024.
- Kirillov et al. *Segment Anything.* ICCV 2023.
- Rother et al. *GrabCut: interactive foreground extraction using iterated graph cuts.* SIGGRAPH 2004.
- Cheng et al. *Boundary IoU: Improving Object-Centric Image Segmentation Evaluation.* CVPR 2021.
- Sofiiuk et al. *Reviving Iterative Training with Mask Guidance for Interactive Segmentation.* ICIP 2022.
- Xiong et al. *EfficientSAM.* CVPR 2024. · Ke et al. *Segment Anything in High Quality.* NeurIPS 2023.
- Benenson et al. *Large-scale interactive object segmentation with human annotators.* CVPR 2019.

BibTeX for all of the above: [`report/references.bib`](report/references.bib).
