"""Interactive annotation tool (Milestone 2): SAM 2 prompting or manual polygon, with timing logs.

Modes
  sam      left click = positive point | right click = negative point | left drag = box
           m = cycle candidate masks | u / Backspace = undo | r = reset
  polygon  left click = add vertex | u / Backspace = remove last vertex | r = clear
Common     a / Enter = accept (logs + exports the mask) | s = skip | q / Esc = save and quit
           p = switch SAM <-> polygon (free-annotation runs only, i.e. with --split)

Timed runs (task file from `python -m annotool.data.make_timing_tasks`):
  python -m annotool.tool.annotate --mode sam     --set S1 --annotator A1
  python -m annotool.tool.annotate --mode polygon --set S2 --annotator A1
Free annotation of a split:
  python -m annotool.tool.annotate --mode sam --split dev --annotator A1

Logs: outputs/sessions/<annotator>_<mode>_<set>.jsonl (one line per object, appended immediately;
re-running the same command resumes after the last logged object) + <...>_results.json (COCO results).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from annotool.config import ROOT, load_config, path_of
from annotool.data.coco_io import CocoSubset, mask_to_rle
from annotool.eval.metrics import first_click_point
from annotool.tool.render import View, compose
from annotool.tool.session_log import SessionLogger, done_ann_ids, export_coco_results, session_stem
from annotool.tool.state import POLYGON, SAM, ObjectState

WINDOW = "annotool - annotation"
KEY_ENTER, KEY_BACKSPACE, KEY_ESC, KEY_SPACE = 13, 8, 27, 32


def load_tasks(cfg: dict, tasks_file: str | None, task_set: str) -> list[dict]:
    path = Path(tasks_file) if tasks_file else Path(cfg["timing"]["tasks_file"])
    path = path if path.is_absolute() else ROOT / path
    if not path.exists():
        sys.exit(f"{path} not found. Run `python -m annotool.data.make_timing_tasks` first.")
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if task_set not in doc["sets"]:
        sys.exit(f"set '{task_set}' not in {path.name}; available: {list(doc['sets'])}")
    return doc["sets"][task_set]


def tasks_from_split(subset: CocoSubset, split: str) -> list[dict]:
    tasks = []
    for image_id in subset.image_ids(split):
        for ann_id in subset.ann_ids(image_id):
            ann = subset.ann(ann_id)
            tasks.append({"image_id": image_id, "ann_id": ann_id, "category_id": ann["category_id"],
                          "category": subset.category_name(ann["category_id"]),
                          "target_xy": list(first_click_point(subset.gt_mask(ann_id)))})
    return tasks


class AnnotationApp:
    def __init__(self, cfg, subset, session, tasks, mode, task_set, annotator, logger, allow_toggle):
        tool = cfg.get("tool", {})
        self.max_w, self.max_h = tool.get("window_max", [1600, 900])
        self.alpha = float(tool.get("overlay_alpha", 0.45))
        self.drag_thr = int(tool.get("drag_threshold_px", 5))
        self.subset, self.session, self.tasks = subset, session, tasks
        self.mode, self.task_set, self.annotator = mode, task_set, annotator
        self.logger, self.allow_toggle = logger, allow_toggle
        self.st: ObjectState | None = None
        self.img = None
        self.image_id = None
        self.view: View | None = None
        self.drag_start = self.drag_cur = None
        self.t_first_action = None
        self.n_done = 0

    # ------------------------------------------------------------------ helpers
    def predict(self, **kw):
        return self.session.predict(**kw)

    def _img_xy(self, x, y):
        h, w = self.img.shape[:2]
        return self.view.to_image(x, y, h, w)

    def _mark_action(self):
        if self.t_first_action is None:
            self.t_first_action = time.perf_counter()

    def _show_message(self, lines, size=(900, 260)):
        frame = np.zeros((size[1], size[0], 3), np.uint8)
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (20, 40 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, frame)

    # ------------------------------------------------------------------ mouse
    def on_mouse(self, event, x, y, flags, param):
        if self.st is None or self.view is None:
            return
        inside = 0 <= x < self.view.disp_w and 0 <= y < self.view.disp_h
        x = min(max(x, 0), self.view.disp_w - 1)
        y = min(max(y, 0), self.view.disp_h - 1)
        self.st.message = ""
        if self.st.mode == POLYGON:
            if event == cv2.EVENT_LBUTTONDOWN and inside:
                self._mark_action()
                self.st.add_vertex(self._img_xy(x, y))
            return
        if event == cv2.EVENT_LBUTTONDOWN and inside:
            self.drag_start = self.drag_cur = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_cur = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            x0, y0 = self.drag_start
            self.drag_start = self.drag_cur = None
            self._mark_action()
            if max(abs(x - x0), abs(y - y0)) > self.drag_thr:
                (ax, ay), (bx, by) = self._img_xy(x0, y0), self._img_xy(x, y)
                self.st.set_box([min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)], self.predict)
            else:
                self.st.add_point(self._img_xy(x0, y0), 1, self.predict)
        elif event == cv2.EVENT_RBUTTONDOWN and inside:
            self._mark_action()
            self.st.add_point(self._img_xy(x, y), 0, self.predict)

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        self._show_message([
            f"Annotator {self.annotator} | mode {self.mode.upper()} | set {self.task_set} | {len(self.tasks)} objects",
            "Annotate the object marked by the magenta crosshair (category shown in the status bar).",
            "Cover the whole visible object; exclude occluders. Accept with 'a' or Enter.",
            "Timing starts when each object appears. Take breaks only between objects.",
            "Press SPACE to start, q to quit.",
        ])
        while True:
            k = cv2.waitKey(50) & 0xFF
            if k == KEY_SPACE:
                break
            if k in (ord("q"), KEY_ESC) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                cv2.destroyAllWindows()
                return
        for i, task in enumerate(self.tasks):
            if self.annotate_object(i, task) == "quit":
                break
        cv2.destroyAllWindows()

    def annotate_object(self, idx: int, task: dict) -> str:
        image_id = int(task["image_id"])
        embed_s = 0.0
        if image_id != self.image_id:
            self.img = self.subset.load_image(image_id)
            self.image_id = image_id
            h, w = self.img.shape[:2]
            self.view = View.fit(h, w, self.max_w, self.max_h)
            if self.session is not None:
                self._show_message([f"Loading object {idx + 1}/{len(self.tasks)} (computing SAM 2 embedding)..."])
                cv2.waitKey(1)
                embed_s = self.session.set_image(self.img)
        h, w = self.img.shape[:2]
        self.st = ObjectState(mode=self.mode)
        self.drag_start = self.drag_cur = None
        self.t_first_action = None
        t_shown = None

        while True:
            elapsed = 0.0 if t_shown is None else time.perf_counter() - t_shown
            status = (f"{self.annotator} | set {self.task_set} | object {idx + 1}/{len(self.tasks)}"
                      f" | target: {task.get('category', '?')} | {elapsed:5.1f}s")
            drag = (self.drag_start, self.drag_cur) if self.drag_start and self.drag_cur else None
            cv2.imshow(WINDOW, compose(self.img, self.st, self.view, status, task.get("target_xy"),
                                       self.alpha, drag))
            if t_shown is None:
                cv2.waitKey(1)                 # make sure the frame is on screen before timing starts
                t_shown = time.perf_counter()
            key = cv2.waitKey(15) & 0xFF
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return "quit"
            if key == 255:
                continue
            self.st.message = ""
            if key in (ord("q"), KEY_ESC):
                return "quit"
            if key in (ord("a"), KEY_ENTER):
                mask = self.st.current_mask(h, w)
                if mask is None or not mask.any():
                    self.st.message = ("need >= 3 vertices" if self.st.mode == POLYGON else "no mask yet")
                    continue
                self._log(idx, task, embed_s, time.perf_counter() - t_shown, t_shown, mask, skipped=False)
                return "next"
            if key == ord("s"):
                self._log(idx, task, embed_s, time.perf_counter() - t_shown, t_shown, None, skipped=True)
                return "next"
            if key in (ord("u"), KEY_BACKSPACE):
                self.st.undo(self.predict if self.st.mode == SAM else None)
            elif key == ord("r"):
                self.st.reset()
            elif key == ord("m") and self.st.mode == SAM:
                self.st.cycle()
            elif key == ord("p") and self.allow_toggle and self.session is not None:
                self.st = ObjectState(mode=POLYGON if self.st.mode == SAM else SAM)
                self.st.message = f"switched to {self.st.mode}"

    def _log(self, idx, task, embed_s, t_interact, t_shown, mask, skipped):
        h, w = self.img.shape[:2]
        rec = {
            "annotator": self.annotator, "mode": self.st.mode, "set": self.task_set, "task_index": idx,
            "image_id": int(task["image_id"]), "ann_id": int(task["ann_id"]),
            "category_id": int(task["category_id"]), "category": task.get("category"),
            "model": getattr(self.session, "name", None) if self.st.mode == SAM else None,
            "image_h": h, "image_w": w,
            "t_embed_s": round(embed_s, 4),
            "t_interact_s": round(t_interact, 3),
            "t_first_action_s": (round(self.t_first_action - t_shown, 3) if self.t_first_action else None),
            "skipped": skipped,
            **self.st.counters(),
            "mask_area": int(mask.sum()) if mask is not None else 0,
            "rle": mask_to_rle(mask) if mask is not None else None,
        }
        self.logger.write(rec)
        self.n_done += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", required=True, choices=[SAM, POLYGON])
    ap.add_argument("--annotator", required=True, help="pseudonymous ID, e.g. A1")
    ap.add_argument("--set", dest="task_set", default=None, help="task set in the tasks file (practice/S1/S2)")
    ap.add_argument("--tasks", default=None, help="tasks file (default: cfg timing.tasks_file)")
    ap.add_argument("--split", default=None, choices=["dev", "test"], help="free annotation of a split")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None, help="output folder (default: outputs/sessions)")
    args = ap.parse_args()

    if (args.task_set is None) == (args.split is None):
        sys.exit("Specify exactly one of --set (timed task set) or --split (free annotation).")

    cfg = load_config(args.config)
    subset = CocoSubset(cfg)
    if args.split:
        tasks, set_name, allow_toggle = tasks_from_split(subset, args.split), f"free-{args.split}", True
    else:
        tasks, set_name, allow_toggle = load_tasks(cfg, args.tasks, args.task_set), args.task_set, False

    out_dir = Path(args.out) if args.out else path_of(cfg, "sessions")
    log_path = out_dir / f"{session_stem(args.annotator, args.mode, set_name)}.jsonl"
    done = done_ann_ids(log_path)
    if done:
        print(f"Resuming {log_path.name}: {len(done)} objects already logged.")
    tasks = [t for t in tasks if int(t["ann_id"]) not in done]
    if args.limit:
        tasks = tasks[:args.limit]
    if not tasks:
        print("Nothing left to annotate.")
        if log_path.exists():
            export_coco_results(log_path)
        return

    session = None
    if args.mode == SAM or allow_toggle:
        from annotool.sam.predictor import SamSession

        print("Loading SAM 2 ...")
        session = SamSession(cfg, args.model)
        session.set_image(subset.load_image(int(tasks[0]["image_id"])))  # warm-up (untimed)

    with SessionLogger(log_path) as logger:
        app = AnnotationApp(cfg, subset, session, tasks, args.mode, set_name, args.annotator, logger, allow_toggle)
        app.run()
    results = export_coco_results(log_path)
    print(f"[ok] {app.n_done} objects logged this run -> {log_path}\n     COCO results -> {results}")


if __name__ == "__main__":
    main()
