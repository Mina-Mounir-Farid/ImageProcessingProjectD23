# Annotation Tool — UI Design (Milestone 1 design, implemented in Milestone 2)

Single OpenCV desktop window (`cv2.imshow` + `cv2.setMouseCallback`). No web stack: it runs offline on a CPU, measures time precisely, and offers the manual polygon mode in the same window so timings are comparable.
Phase 1 shipped the prompting prototype `src/annotool/tool/click_demo.py` (kept). Phase 2 implements the full tool:
- `src/annotool/tool/annotate.py`: application, task loop, timing
- `state.py`: per-object prompts, undo and counters; unit-tested without SAM
- `render.py`: frame composition
- `session_log.py`: JSONL logs and COCO-results export

Phase 2 status bar (3 lines):
1. annotator, set, object i/N, target category, elapsed seconds
2. mode, prompt counts, candidate and score, decoder ms, messages
3. key help

Before the first object, a start screen waits for SPACE.

## 1. Layout
```
+---------------------------------------------------------------+
|  image (scaled to fit 1600x900, never upscaled)                |
|   - current mask: blue overlay (alpha 0.45) + contour          |
|   - positive clicks: green star, negative clicks: red star     |
|   - box: yellow rectangle; thin live preview while dragging     |
|   - [Phase 2] target crosshair + category name                 |
+---------------------------------------------------------------+
| status: image i/N, id, embed time, +pos -neg, box, cand, score |
| help line                                                      |
+---------------------------------------------------------------+
```
Prompt coordinates are mapped from display to original pixels (`/ scale`) before calling SAM 2.

## 2. Input map
| Input | Phase 1 prototype | Phase 2 tool — SAM mode | Phase 2 tool — polygon mode |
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

## 4. State machine (Phase 2)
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
