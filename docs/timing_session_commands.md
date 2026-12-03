# Timing session — exact commands (A1 / A2 / A3)

All three annotators use the **same laptop** (`g:\D\temp\phase2`), one after another,
so the times are comparable. Each session is ~15–25 min. Only the pseudonymous ID is stored.

## Before you start (once per PowerShell window)
```powershell
cd g:\D\temp\phase2
```
Then run the commands for your ID below **in order**, top to bottom. Use the venv's Python
directly (no activation needed). Finish one window (accept/skip every object) before moving on.

The timer for each object starts when it appears and stops when you press **Enter/a**.
Take breaks only on the start screen or between objects. `q` saves and quits; re-running the
same command resumes where you left off.

---

## A1
```powershell
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A1 --set practice --mode polygon
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A1 --set practice --mode sam
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A1 --set S1 --mode polygon
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A1 --set S2 --mode sam
```

## A2
```powershell
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A2 --set practice --mode polygon
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A2 --set practice --mode sam
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A2 --set S1 --mode sam
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A2 --set S2 --mode polygon
```

## A3
```powershell
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A3 --set practice --mode polygon
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A3 --set practice --mode sam
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A3 --set S2 --mode polygon
.\.venv\Scripts\python.exe -m annotool.tool.annotate --annotator A3 --set S1 --mode sam
```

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

Each set: **practice = 5** objects (not analysed), **S1 = 15**, **S2 = 15**.

---

## After all three have finished
From `g:\D\temp\phase2`:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\finish_m2.ps1
```
This runs the timing analysis, adds the timing figure, regenerates every report number,
and recompiles `report/m2_progress.pdf`. The red "pending" marks disappear and the MVP
status becomes "reached". Then commit `outputs/sessions/*.jsonl` and do the small manual
report edits (date, task table, challenges) before submitting.
