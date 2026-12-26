# Annotation Tool - UI Design

The annotation application uses a **Tkinter desktop window** with a central image canvas
and a persistent control panel beside it. OpenCV still renders masks, points, boxes, and
polygon outlines; Tkinter provides the mode chooser, window layout, accessible buttons,
and keyboard-focusable controls. It runs locally on CPU; no web service is needed.

The start screen offers two choices:

- **SAM 2 assisted annotation:** prompt the model with clicks and boxes, then accept or
  correct the proposed mask.
- **Manual polygon drawing:** place vertices around the object and accept the filled
  polygon.

Free-annotation runs opened with `run.ps1 tool` show the chooser. Timed study commands
specify a mode explicitly and skip the chooser, preserving the counterbalanced schedule.
The Phase 1 `src/annotool/tool/click_demo.py` remains the earlier OpenCV-only prototype.
`src/annotool/tool/annotate.py` connects the Tkinter shell to the annotation engine;
`state.py` owns prompts, masks, undo and counters; `render.py` composes the image frame;
and `session_log.py` writes resumable JSONL logs and COCO-results exports.

The control panel remains visible next to the image and contains buttons for accept,
undo, reset, candidate cycling, skip, help, fullscreen, and quit. Buttons can be reached
with Tab / Shift+Tab and activated with Enter or Space. Image prompts are still placed
directly on the image with the mouse.

## 1. Layout
```
| Image canvas (resized to fit; original mask coordinates kept) | Control panel           |
| - proposed mask: blue overlay and contour                     | Current mode / object   |
| - positive / negative prompts: green / red markers             | Accept / finish         |
| - box: yellow outline, live preview while dragging             | Undo / reset            |
| - target crosshair and category                                | Cycle candidates        |
|                                                                | Skip / help / switch    |
|                                                                | Fullscreen / save & quit|
```
Prompt coordinates are mapped from the resized canvas back to original image pixels before
calling SAM 2. The image is never altered for scoring or export.
The side-panel buttons perform the same actions as the keyboard shortcuts and remain
visible while annotating; use Tab / Shift+Tab to focus them and Enter or Space to activate.

## 2. Input map
| Input | Phase 1 prototype | Current tool — SAM mode | Current tool — polygon mode |
|---|---|---|---|
| Left click | positive point | positive point | add vertex |
| Right click | negative point | negative point | — |
| Left drag (> 5 px) | box | box (replaces previous) | — |
| `m` | cycle candidates | cycle candidates | — |
| `u` / Backspace | undo last prompt | undo | remove last vertex |
| `r` | reset | reset object | clear polygon |
| `n` / `b` | next / previous image | — | — |
| `a` / Enter | — | accept → log + export | close polygon → log + export |
| `s` | — | skip (reason logged) | skip |
| `p` | — | switch to polygon mode (free-annotation runs only; timed runs fix the mode per task set) | switch back to SAM mode |
| `q` / Esc | quit | save + quit | save + quit |

## 3. Prediction rule
- One `predict` call with **all** current points and the box.
- `multimask_output=True` only for a single click without a box (an ambiguous prompt). The highest predicted-IoU candidate is shown; `m` cycles the 3 candidates.
- Phase 3: corrective clicks also pass the previous low-res logits as `mask_input`.

## 4. State machine
```
LOAD_IMAGE (set_image, untimed) -> SHOW_TARGET (t_shown) -> PROMPTING <-> PROMPTING
      ^                                                         | accept / skip
      +------------------- NEXT_OBJECT <------------------------+  (t_accept, log, export)
```

## 5. Logged per object (Phase 2, JSONL)
`annotator, mode, set, image_id, ann_id, category_id, t_embed_s, t_interact_s, n_pos, n_neg, n_box,
n_vertices, n_undo, n_cycle, n_interactions, skipped, rle` → scored against GT by `eval/metrics.py`.

## 6. Usability decisions
- The image embedding is computed before the target is shown, so the timer measures only human effort.
- The GT mask is never displayed. The target is indicated identically in both modes.
- Masks are exported at full resolution as COCO RLE, so no resampling error is introduced.
