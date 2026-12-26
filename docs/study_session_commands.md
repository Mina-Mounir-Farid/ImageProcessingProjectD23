# User-study session — exact commands (P1 – P4)

Task file: `data/subset/study_tasks.json`. Logs go to `outputs/study_sessions/` (kept separate from the
Phase 2 pilot logs in `outputs/sessions/`). Protocol: `docs/user_study_protocol.md`.
Only the pseudonymous ID (P1 … P4) is stored.

## Before you start (once per terminal)
Linux / macOS (this project's environment):
```bash
cd /workspace/ImageProcessingProjectD23
export PYTHONPATH=src
PY=/workspace/sam2_venv/bin/python
```
Windows (PowerShell), from the project folder, using the project's venv:
```powershell
cd <project folder>
$env:PYTHONPATH = "src"
# replace "$PY" below by .\.venv\Scripts\python.exe
```
Run the commands for your ID **in order**, top to bottom. Finish each window (accept or skip every object)
before starting the next. `q` saves and quits; re-running the same command resumes where you left off.
The `--tasks` and `--out` flags are required: without them the tool would use the Phase 2 task file and folder.

## P1
```bash
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P1 --set practice --mode polygon --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P1 --set practice --mode sam --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P1 --set S3 --mode polygon --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P1 --set S4 --mode sam --out outputs/study_sessions
```
Files written: `outputs/study_sessions/P1_polygon_practice.jsonl`, `outputs/study_sessions/P1_sam_practice.jsonl`, `outputs/study_sessions/P1_polygon_S3.jsonl`, `outputs/study_sessions/P1_sam_S4.jsonl` (plus `_results.json`).

## P2
```bash
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P2 --set practice --mode polygon --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P2 --set practice --mode sam --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P2 --set S3 --mode sam --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P2 --set S4 --mode polygon --out outputs/study_sessions
```
Files written: `outputs/study_sessions/P2_polygon_practice.jsonl`, `outputs/study_sessions/P2_sam_practice.jsonl`, `outputs/study_sessions/P2_sam_S3.jsonl`, `outputs/study_sessions/P2_polygon_S4.jsonl` (plus `_results.json`).

## P3
```bash
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P3 --set practice --mode polygon --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P3 --set practice --mode sam --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P3 --set S4 --mode polygon --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P3 --set S3 --mode sam --out outputs/study_sessions
```
Files written: `outputs/study_sessions/P3_polygon_practice.jsonl`, `outputs/study_sessions/P3_sam_practice.jsonl`, `outputs/study_sessions/P3_polygon_S4.jsonl`, `outputs/study_sessions/P3_sam_S3.jsonl` (plus `_results.json`).

## P4
```bash
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P4 --set practice --mode polygon --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P4 --set practice --mode sam --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P4 --set S4 --mode sam --out outputs/study_sessions
$PY -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator P4 --set S3 --mode polygon --out outputs/study_sessions
```
Files written: `outputs/study_sessions/P4_polygon_practice.jsonl`, `outputs/study_sessions/P4_sam_practice.jsonl`, `outputs/study_sessions/P4_sam_S4.jsonl`, `outputs/study_sessions/P4_polygon_S3.jsonl` (plus `_results.json`).

---

## Controls (full details in `docs/annotator_instructions.md`)

| Key / mouse | Manual polygon | SAM 2 tool |
|---|---|---|
| Left click | add a vertex on the outline | positive point (on the object) |
| Right click | — | negative point (on the background) |
| Left drag (>5 px) | — | draw a box around the object |
| `m` | — | cycle the 3 masks of a single click |
| `u` / Backspace | remove last vertex | undo last prompt |
| `r` | clear all | reset |
| `a` / Enter | close polygon (≥3 vertices) → accept | accept the blue mask |
| `s` | skip (target unclear) | skip |
| `q` / Esc | save & quit (resume by re-running) | same |

**What to annotate:** the object under the magenta crosshair (category shown in the status bar).
Cover the whole visible part; don't include occluders. Work at a normal, careful pace.

Each set: **practice = 5** objects on 3 images (not analysed), **S3 = 21** objects on 9 images, **S4 = 22** objects on 9 images.

## After each participant
Fill in the SUS questionnaire (`docs/sus_questionnaire.md`) and add one row to `outputs/study_sessions/sus.csv`
(start from `outputs/study_sessions/sus_template.csv`; header `participant_id,q1,...,q10,notes`).

## After all participants have finished
```bash
$PY -m annotool.eval.user_study_stats --sessions outputs/study_sessions --sus outputs/study_sessions/sus.csv
```
Writes `outputs/tables/m3_user_study.{csv,tex}`, `outputs/tables/m3_sim_vs_real.{csv,tex}` and
`outputs/figures/m3_user_study.png`. If no sessions exist yet, it writes nothing.
