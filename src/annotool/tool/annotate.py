"""Interactive annotation tool (Milestone 2): SAM 2 prompting or manual polygon, with timing logs.

Modes
  sam      left click = positive point | right click = negative point | left drag = box
           m = cycle candidate masks | u / Backspace = undo | r = reset
           iterative refinement (tool.feed_previous_logits: true): corrective clicks / a box added after a
           mask is shown reuse the displayed candidate's low-res logits as mask_input
  polygon  left click = add vertex | u / Backspace = remove last vertex | r = clear
Common     a / Enter = accept (logs + exports the mask) | s = skip (shows a short confirmation) | q / Esc = save and quit
           h / ? = toggle help overlay | f = toggle full-screen / windowed (full-screen by default)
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

KEY_ENTER, KEY_BACKSPACE, KEY_ESC, KEY_SPACE = 13, 8, 27, 32


def choose_mode() -> str | None:
    """Show the Tkinter start screen and return the selected annotation mode."""
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("SAM 2 Annotator")
    root.geometry("560x390")
    root.resizable(False, False)
    root.configure(background="#f3f5f8")
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"), background="#f3f5f8", foreground="#172033")
    style.configure("Subtitle.TLabel", font=("Segoe UI", 10), background="#f3f5f8", foreground="#536176")
    style.configure("Mode.TButton", font=("Segoe UI", 12, "bold"), padding=(16, 14))

    selected: dict[str, str | None] = {"mode": None}

    def select(mode: str) -> None:
        selected["mode"] = mode
        root.destroy()

    body = ttk.Frame(root, padding=32)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text="Choose how to annotate", style="Title.TLabel").pack(anchor="w", pady=(8, 8))
    ttk.Label(
        body,
        text="Choose a mode for this session. In free SAM runs, press P to switch to polygon drawing.",
        style="Subtitle.TLabel",
        wraplength=480,
    ).pack(anchor="w", pady=(0, 24))
    ttk.Button(
        body,
        text="SAM 2 assisted annotation\nClick or drag a box to create and refine a mask",
        style="Mode.TButton",
        command=lambda: select(SAM),
    ).pack(fill="x", pady=8)
    ttk.Button(
        body,
        text="Manual polygon drawing\nClick around the object's boundary, then accept",
        style="Mode.TButton",
        command=lambda: select(POLYGON),
    ).pack(fill="x", pady=8)
    ttk.Label(body, text="Keyboard: 1 = SAM 2    2 = polygon    Esc = cancel", style="Subtitle.TLabel").pack(
        anchor="w", pady=(20, 0)
    )
    root.bind("<KeyPress-1>", lambda _event: select(SAM))
    root.bind("<KeyPress-2>", lambda _event: select(POLYGON))
    root.bind("<Escape>", lambda _event: root.destroy())
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
    return selected["mode"]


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
        # Phase 3: iterative mask-logit refinement (corrective prompts reuse the displayed mask)
        self.feed_previous_logits = bool(tool.get("feed_previous_logits", True))
        # Phase 3: background image-embedding prefetch
        self.prefetch = bool(tool.get("prefetch", True))
        self.prefetcher = None
        if self.prefetch and session is not None:
            from annotool.sam.prefetch import EmbeddingPrefetcher

            self.prefetcher = EmbeddingPrefetcher(session)
        # Phase 3: UX polish - help overlay, skip confirmation, full-screen window
        self.show_help = False
        self.fullscreen = bool(tool.get("fullscreen", True))
        self.windowed_size = tuple(int(v) for v in tool.get("windowed_size", [960, 600]))
        self.windowed_pos = tuple(int(v) for v in tool.get("windowed_pos", [160, 100]))
        self._canvas_map: tuple[int, int, float] | None = None
        self.skip_confirm_ms = int(tool.get("skip_confirm_ms", 400))
        self.toast: str | None = None
        self.drag_thr = int(tool.get("drag_threshold_px", 5))
        self._root = None
        self._canvas = None
        self._photo = None
        self._owns_root = True
        self._pending_key: int | None = None
        self._closed = False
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

    def _build_window(self) -> None:
        import tkinter as tk
        from tkinter import ttk

        self._tk = tk
        # Only one tkinter.Tk may exist per process. When the graphical launcher is driving the
        # session it already owns the root, so attach to it as a Toplevel instead of creating a
        # second interpreter (which breaks image handles and raises on teardown). Running
        # `annotate.py` on its own still creates the root, and _destroy_window only tears down
        # what it created.
        existing = getattr(tk, "_default_root", None)
        self._owns_root = existing is None
        self._root = tk.Tk() if self._owns_root else tk.Toplevel(existing)
        self._root.title("SAM 2 Annotator")
        self._root.configure(background="#edf1f6")
        self._root.minsize(900, 580)
        self._root.geometry(f"{self.windowed_size[0]}x{self.windowed_size[1]}+{self.windowed_pos[0]}+{self.windowed_pos[1]}")
        self._root.columnconfigure(0, weight=1)
        self._root.rowconfigure(1, weight=1)
        self._root.protocol("WM_DELETE_WINDOW", self._request_close)

        style = ttk.Style(self._root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("App.TFrame", background="#edf1f6")
        style.configure("Panel.TFrame", background="#ffffff")
        style.configure("Title.TLabel", background="#edf1f6", foreground="#172033",
                        font=("Segoe UI", 16, "bold"))
        style.configure("PanelTitle.TLabel", background="#ffffff", foreground="#172033",
                        font=("Segoe UI", 12, "bold"))
        style.configure("Info.TLabel", background="#ffffff", foreground="#536176",
                        font=("Segoe UI", 10), wraplength=245)
        style.configure("Action.TButton", font=("Segoe UI", 10), padding=(8, 7))
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(8, 8))

        header = ttk.Frame(self._root, style="App.TFrame", padding=(18, 12))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="SAM 2 Annotator", style="Title.TLabel").pack(side="left")
        ttk.Label(
            header,
            text="Click/box-assisted masks or manual polygons",
            style="Info.TLabel",
        ).pack(side="left", padx=(14, 0))

        content = ttk.Frame(self._root, style="App.TFrame", padding=(12, 0, 12, 12))
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)

        self._canvas = tk.Canvas(content, background="#172033", highlightthickness=0, cursor="crosshair")
        self._canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self._canvas.bind("<ButtonPress-1>", lambda event: self.on_mouse(cv2.EVENT_LBUTTONDOWN, event.x, event.y, 0, None))
        self._canvas.bind("<B1-Motion>", lambda event: self.on_mouse(cv2.EVENT_MOUSEMOVE, event.x, event.y, 0, None))
        self._canvas.bind("<ButtonRelease-1>", lambda event: self.on_mouse(cv2.EVENT_LBUTTONUP, event.x, event.y, 0, None))
        self._canvas.bind("<ButtonPress-3>", lambda event: self.on_mouse(cv2.EVENT_RBUTTONDOWN, event.x, event.y, 0, None))

        panel = ttk.Frame(content, style="Panel.TFrame", padding=16, width=290)
        panel.grid(row=0, column=1, sticky="ns")
        panel.grid_propagate(False)
        panel.columnconfigure(0, weight=1)
        ttk.Label(panel, text="Session", style="PanelTitle.TLabel").grid(row=0, column=0, sticky="w")
        self._task_label = ttk.Label(panel, text=f"{self.annotator} · {self.task_set}",
                                     style="Info.TLabel")
        self._task_label.grid(row=1, column=0, sticky="w", pady=(5, 12))
        ttk.Separator(panel).grid(row=2, column=0, sticky="ew", pady=(0, 12))
        ttk.Label(panel, text="Controls", style="PanelTitle.TLabel").grid(row=3, column=0, sticky="w")

        self._action_buttons = {}
        actions = [
            ("Accept mask / finish polygon   Enter", KEY_ENTER, "Primary.TButton"),
            ("Undo last action   U", ord("u"), "Action.TButton"),
            ("Reset current object   R", ord("r"), "Action.TButton"),
            ("Cycle mask candidates   M", ord("m"), "Action.TButton"),
            ("Skip object   S", ord("s"), "Action.TButton"),
            ("Help / shortcuts   H", ord("h"), "Action.TButton"),
        ]
        row = 4
        for label, key, button_style in actions:
            button = ttk.Button(
                panel,
                text=label,
                style=button_style,
                takefocus=True,
                command=lambda action=key: self._queue_key(action),
            )
            button.grid(row=row, column=0, sticky="ew", pady=3)
            self._action_buttons[key] = button
            row += 1

        self._switch_button = ttk.Button(
            panel, text="Switch SAM / polygon   P", style="Action.TButton",
            takefocus=True, command=lambda: self._queue_key(ord("p"))
        )
        self._switch_button.grid(row=row, column=0, sticky="ew", pady=3)
        row += 1
        ttk.Button(
            panel, text="Toggle full screen   F", style="Action.TButton",
            takefocus=True, command=lambda: self._queue_key(ord("f"))
        ).grid(row=row, column=0, sticky="ew", pady=3)
        row += 1
        ttk.Button(
            panel, text="Save and quit   Esc", style="Action.TButton",
            takefocus=True, command=self._request_close
        ).grid(row=row, column=0, sticky="ew", pady=3)
        row += 1
        self._prompt_hint = ttk.Label(panel, text="", style="Info.TLabel")
        self._prompt_hint.grid(row=row, column=0, sticky="w", pady=(14, 4))
        row += 1
        self._status_label = ttk.Label(panel, text="Press Start when ready.", style="Info.TLabel")
        self._status_label.grid(row=row, column=0, sticky="w", pady=(4, 12))
        row += 1
        ttk.Button(
            panel, text="Start session   Space", style="Primary.TButton",
            takefocus=True, command=lambda: self._queue_key(KEY_SPACE)
        ).grid(row=row, column=0, sticky="ew", pady=(12, 0))

        self._root.bind("<KeyPress>", self._on_key)
        self._refresh_sidebar()
        if self.fullscreen:
            self._apply_fullscreen()
        self._root.update_idletasks()
        self._root.update()
        self._canvas.focus_set()

    def _queue_key(self, key: int) -> None:
        self._pending_key = key

    def _request_close(self) -> None:
        self._closed = True
        self._pending_key = KEY_ESC

    def _on_key(self, event) -> None:
        if event.keysym in ("Return", "KP_Enter"):
            self._queue_key(KEY_ENTER)
        elif event.keysym == "BackSpace":
            self._queue_key(KEY_BACKSPACE)
        elif event.keysym == "Escape":
            self._queue_key(KEY_ESC)
        elif event.keysym == "space":
            self._queue_key(KEY_SPACE)
        elif event.char:
            self._queue_key(ord(event.char.lower()))

    def _wait_key(self, delay_ms: int) -> int:
        deadline = time.perf_counter() + delay_ms / 1000
        while True:
            try:
                self._root.update_idletasks()
                self._root.update()
            except self._tk.TclError:
                self._closed = True
                return KEY_ESC
            if self._closed:
                return KEY_ESC
            if self._pending_key is not None:
                key, self._pending_key = self._pending_key, None
                return key
            if time.perf_counter() >= deadline:
                return 255
            time.sleep(0.005)

    def _refresh_sidebar(self, idx: int | None = None, task: dict | None = None) -> None:
        if self._root is None:
            return
        mode = self.st.mode if self.st is not None else self.mode
        if task is not None and idx is not None:
            self._task_label.configure(
                text=f"{self.annotator} · {self.task_set}\nObject {idx + 1}/{len(self.tasks)} · {task.get('category', '?')}"
            )
        self._prompt_hint.configure(
            text=("Left click: positive point · right click: negative point\n"
                  "Drag: box. Select a point on the image; use buttons or shortcuts to finish.")
            if mode == SAM else
            "Click the image to add polygon vertices.\nAt least three vertices are needed to accept."
        )
        cycle = self._action_buttons.get(ord("m"))
        if cycle is not None:
            cycle.configure(state=("normal" if mode == SAM else "disabled"))
        self._switch_button.configure(state=("normal" if self.allow_toggle and self.session is not None else "disabled"))

    def _show_message(self, lines, size=(900, 260)):
        need = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)[0][0] for t in lines) + 40
        frame = np.zeros((size[1], max(size[0], need), 3), np.uint8)
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (20, 40 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 1, cv2.LINE_AA)
        self._present(frame)

    # ------------------------------------------------------------------ mouse
    def on_mouse(self, event, x, y, flags, param):
        if self.st is None or self.view is None:
            return
        if self._canvas_map is not None:   # canvas coordinates -> displayed frame coordinates
            ox, oy, cs = self._canvas_map
            x, y = int(round((x - ox) / cs)), int(round((y - oy) / cs))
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

    # ------------------------------------------------------------------ display (Tkinter canvas beside persistent controls)
    def _present(self, frame: np.ndarray) -> None:
        """Render a BGR frame into the Tkinter image canvas, preserving its aspect ratio."""
        if self._canvas is None or self._root is None:
            return
        from PIL import Image, ImageTk

        self._root.update_idletasks()
        cw = max(1, self._canvas.winfo_width())
        ch = max(1, self._canvas.winfo_height())
        fitted, ox, oy, scale = self._fit_frame(frame, cw, ch)
        rgb = cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._canvas_map = (ox, oy, scale)
        self._canvas.delete("all")
        self._canvas.create_image(ox, oy, image=self._photo, anchor="nw")

    @staticmethod
    def _fit_frame(frame: np.ndarray, canvas_w: int, canvas_h: int) -> tuple[np.ndarray, int, int, float]:
        """Fit a frame to a canvas without changing its aspect ratio; return image and offsets."""
        fh, fw = frame.shape[:2]
        scale = min(canvas_w / fw, canvas_h / fh)
        nw, nh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        ox, oy = (canvas_w - nw) // 2, (canvas_h - nh) // 2
        return resized, ox, oy, scale

    def _apply_fullscreen(self) -> None:
        if self._root is None:
            return
        self._root.attributes("-fullscreen", self.fullscreen)
        if not self.fullscreen:
            self._apply_windowed()

    def _apply_windowed(self) -> None:
        """Restore the configured windowed size and position."""
        try:
            width, height = self.windowed_size
            x, y = self.windowed_pos
            self._root.geometry(f"{width}x{height}+{x}+{y}")
        except self._tk.TclError:
            pass

    def _toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        self._apply_fullscreen()
        print(f"[window] {'full-screen' if self.fullscreen else 'windowed ' + str(tuple(self.windowed_size))}", flush=True)

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        self._build_window()
        self._show_message([
            f"Annotator {self.annotator} | mode {self.mode.upper()} | set {self.task_set} | {len(self.tasks)} objects",
            "Annotate the object marked by the magenta crosshair (category shown in the status bar).",
            "Cover the whole visible object; exclude occluders. Accept with 'a' or Enter.",
            "Use the buttons beside the image or keyboard shortcuts to annotate.",
            "Timing starts when each object appears. Press Start / SPACE when ready.",
        ])
        while True:
            k = self._wait_key(50)
            if k == KEY_SPACE:
                break
            if k in (ord("q"), KEY_ESC):
                if self.prefetcher is not None:
                    self.prefetcher.close()
                self._destroy_window()
                return
            if k == ord("f"):
                self._toggle_fullscreen()
        try:
            for i, task in enumerate(self.tasks):
                if self.annotate_object(i, task) == "quit":
                    break
        finally:
            if self.prefetcher is not None:
                self.prefetcher.close()
            self._destroy_window()

    def _destroy_window(self) -> None:
        if self._root is not None:
            try:
                self._root.destroy()          # Toplevel or Tk: closes only this window
            except self._tk.TclError:
                pass
            self._root = None
            self._canvas = None
            self._photo = None                # drop the image handle with its interpreter

    def _next_distinct_image(self, idx: int, image_id: int) -> int | None:
        """image_id of the first later task that is on a different image (None if there is none)."""
        for t in self.tasks[idx + 1:]:
            if int(t["image_id"]) != image_id:
                return int(t["image_id"])
        return None

    def _prefetch_after(self, idx: int, image_id: int) -> None:
        if self.prefetcher is None:
            return
        nxt = self._next_distinct_image(idx, image_id)
        if nxt is not None:
            self.prefetcher.prefetch(nxt, self.subset.load_image(nxt))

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
                self._wait_key(1)
                if self.prefetcher is not None:
                    # prefetched in the background -> ~0 ms wait; otherwise synchronous set_image
                    embed_s = self.prefetcher.activate(image_id, self.img)
                else:
                    embed_s = self.session.set_image(self.img)
        if self.fullscreen:
            self._apply_fullscreen()
        self._prefetch_after(idx, image_id)
        h, w = self.img.shape[:2]
        self.toast = None
        self.st = ObjectState(mode=self.mode, feed_previous_logits=self.feed_previous_logits)
        self.drag_start = self.drag_cur = None
        self.t_first_action = None
        t_shown = None
        self._refresh_sidebar(idx, task)

        while True:
            elapsed = 0.0 if t_shown is None else time.perf_counter() - t_shown
            status = (f"{self.annotator} | set {self.task_set} | object {idx + 1}/{len(self.tasks)}"
                      f" | target: {task.get('category', '?')} | {elapsed:5.1f}s")
            drag = (self.drag_start, self.drag_cur) if self.drag_start and self.drag_cur else None
            self._present(compose(self.img, self.st, self.view, status, task.get("target_xy"),
                                       self.alpha, drag, show_help=self.show_help, toast=self.toast))
            if t_shown is None:
                self._wait_key(1)               # make sure the frame is on screen before timing starts
                t_shown = time.perf_counter()
            key = self._wait_key(15)
            if self._closed:
                return "quit"
            if key == 255:
                continue
            self.st.message = ""
            self.toast = None
            if key in (ord("h"), ord("?")):
                self.show_help = not self.show_help   # view only: prompts and timing are untouched
                continue
            if key == ord("f"):
                self._toggle_fullscreen()
                continue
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
                if self.skip_confirm_ms > 0:
                    self.st.message = "Skipped - advancing..."
                    self.toast = "Skipped object (logged) -> advancing to next"
                    self._present(compose(self.img, self.st, self.view, status, task.get("target_xy"),
                                               self.alpha, None, show_help=self.show_help, toast=self.toast))
                    self._wait_key(self.skip_confirm_ms)
                    self.toast = None
                return "next"
            if key in (ord("u"), KEY_BACKSPACE):
                self.st.undo(self.predict if self.st.mode == SAM else None)
            elif key == ord("r"):
                self.st.reset()
            elif key == ord("m") and self.st.mode == SAM:
                self.st.cycle()
            elif key == ord("p") and self.allow_toggle and self.session is not None:
                self.st = ObjectState(mode=POLYGON if self.st.mode == SAM else SAM,
                                      feed_previous_logits=self.feed_previous_logits)
                self.st.message = f"switched to {self.st.mode}"
                self._refresh_sidebar(idx, task)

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
    ap.add_argument("--mode", choices=[SAM, POLYGON],
                    help="annotation mode; omit on free runs to choose on the Tkinter start screen")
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
    if args.mode is None:
        if args.task_set is not None:
            sys.exit("Timed task sets require an explicit --mode so the counterbalanced schedule is preserved.")
        args.mode = choose_mode()
        if args.mode is None:
            return

    cfg = load_config(args.config)
    subset = CocoSubset(cfg)
    if args.split:
        tasks = tasks_from_split(subset, args.split)
        set_name = f"free-{args.split}"
        allow_toggle = args.mode == SAM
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
