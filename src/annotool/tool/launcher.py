"""Graphical launcher: main menu, guided user-study flow, and free annotation.

Replaces the old two-button start screen, which destroyed itself as soon as a mode was picked and
then left the user staring at nothing for the several seconds SAM 2 takes to load on CPU. Here the
window **stays open for the whole session**: picking an option switches it to a loading screen that
reports each step as it happens, and the window is only hidden once the annotator window is actually
on screen. When the session ends it comes back with a summary.

Screens
  main    choose: guided study session | free annotation | controls reference
  study   pick a participant, see their counterbalanced schedule with per-block progress, and run
          the next block -- the order comes from data/subset/study_tasks.json, not from this file
  free    pick SAM 2 or polygon and a split, for practice or demos (never study data)
  load    live progress while the subset, the checkpoint and the first embedding are prepared

Usage:  python -m annotool.tool.launcher
        run.ps1 menu   /   run.sh menu
"""
from __future__ import annotations

import json
import queue
import sys
import threading
import traceback
from pathlib import Path

from annotool.config import ROOT, load_config, path_of
from annotool.tool.session_log import SessionLogger, done_ann_ids, export_coco_results, session_stem
from annotool.tool.state import POLYGON, SAM

ICON = ROOT / "assets" / "annotool.ico"
STUDY_TASKS = ROOT / "data" / "subset" / "study_tasks.json"
STUDY_OUT = "outputs/study_sessions"

BG = "#f3f5f8"
CARD = "#ffffff"
INK = "#172033"
MUTED = "#536176"
ACCENT = "#1f4e79"
GOOD = "#1b6b3a"
WARN = "#a3611d"
LINE = "#d7dde6"

MODE_LABEL = {SAM: "SAM 2", POLYGON: "Manual polygon"}


# ----------------------------------------------------------------------------- study progress
def load_schedule(path: Path = STUDY_TASKS) -> tuple[dict[str, list[tuple[str, str]]], dict[str, int]]:
    """Per-participant schedule and objects-per-set, read from the committed task file."""
    if not path.exists():
        return {}, {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    schedule = {p: [tuple(step) for step in steps] for p, steps in (doc.get("schedule") or {}).items()}
    sizes = {name: len(items) for name, items in (doc.get("sets") or {}).items()}
    return schedule, sizes


def block_progress(sessions_dir: Path, participant: str, task_set: str, mode: str,
                   total: int) -> tuple[int, int]:
    """(objects logged, total) for one scheduled block."""
    log = sessions_dir / f"{session_stem(participant, mode, task_set)}.jsonl"
    return len(done_ann_ids(log)), total


# ----------------------------------------------------------------------------- the launcher
class Launcher:
    def __init__(self, config: str | None = None) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.config_path = config
        self.cfg = load_config(config)
        self.sessions_dir = ROOT / STUDY_OUT
        self.schedule, self.set_sizes = load_schedule()
        self.participant = next(iter(self.schedule), "P1")
        self._queue: queue.Queue = queue.Queue()
        self._pending = None            # session to run on the main thread once loading finishes

        self.root = tk.Tk()
        self.root.title("SAM 2 Annotation Tool — Project 23")
        self.root.geometry("720x560")
        self.root.minsize(680, 520)
        self.root.configure(background=BG)
        self._set_icon()
        self._style()

        self.body = ttk.Frame(self.root, style="Bg.TFrame")
        self.body.pack(fill="both", expand=True)
        self.show_main()
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)

    # ------------------------------------------------------------------ chrome
    def _set_icon(self) -> None:
        if not ICON.exists():
            return
        try:
            self.root.iconbitmap(default=str(ICON))
        except Exception:                                  # non-Windows Tk builds
            try:
                png = ICON.with_suffix(".png")
                if png.exists():
                    self._icon_img = self.tk.PhotoImage(file=str(png))
                    self.root.iconphoto(True, self._icon_img)
            except Exception:
                pass

    def _style(self) -> None:
        st = self.ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except self.tk.TclError:
            pass
        st.configure("Bg.TFrame", background=BG)
        st.configure("Card.TFrame", background=CARD, relief="flat")
        st.configure("H1.TLabel", font=("Segoe UI", 22, "bold"), background=BG, foreground=INK)
        st.configure("H2.TLabel", font=("Segoe UI", 13, "bold"), background=CARD, foreground=INK)
        st.configure("Sub.TLabel", font=("Segoe UI", 10), background=BG, foreground=MUTED)
        st.configure("CardSub.TLabel", font=("Segoe UI", 9), background=CARD, foreground=MUTED)
        st.configure("Step.TLabel", font=("Segoe UI", 10), background=CARD, foreground=INK)
        st.configure("Good.TLabel", font=("Segoe UI", 10, "bold"), background=CARD, foreground=GOOD)
        st.configure("Warn.TLabel", font=("Segoe UI", 10, "bold"), background=CARD, foreground=WARN)
        st.configure("Big.TButton", font=("Segoe UI", 11, "bold"), padding=(14, 12))
        st.configure("Go.TButton", font=("Segoe UI", 11, "bold"), padding=(14, 10))
        st.configure("Flat.TButton", font=("Segoe UI", 10), padding=(10, 6))

    def _clear(self):
        for w in self.body.winfo_children():
            w.destroy()
        return self.ttk.Frame(self.body, style="Bg.TFrame", padding=26)

    def _header(self, parent, title: str, subtitle: str, back: bool = False) -> None:
        row = self.ttk.Frame(parent, style="Bg.TFrame")
        row.pack(fill="x")
        self.ttk.Label(row, text=title, style="H1.TLabel").pack(side="left")
        if back:
            self.ttk.Button(row, text="‹  Menu", style="Flat.TButton",
                            command=self.show_main).pack(side="right")
        self.ttk.Label(parent, text=subtitle, style="Sub.TLabel", wraplength=640,
                       justify="left").pack(anchor="w", pady=(6, 18))

    def _card(self, parent, pady=(0, 12)):
        outer = self.tk.Frame(parent, background=LINE, bd=0)
        outer.pack(fill="x", pady=pady)
        inner = self.ttk.Frame(outer, style="Card.TFrame", padding=16)
        inner.pack(fill="x", padx=1, pady=1)
        return inner

    # ------------------------------------------------------------------ main menu
    def show_main(self) -> None:
        f = self._clear()
        f.pack(fill="both", expand=True)
        self._header(f, "SAM 2 Annotation Tool",
                     "Frozen SAM 2.1 Hiera-Tiny on CPU · Team D23-G1 · Catalogue Project 23")

        c = self._card(f)
        self.ttk.Label(c, text="Run a user-study session", style="H2.TLabel").pack(anchor="w")
        self.ttk.Label(c, text="Guided, in the counterbalanced order. Shows which blocks a "
                               "participant has finished and starts the next one.",
                       style="CardSub.TLabel", wraplength=600, justify="left").pack(anchor="w", pady=(2, 10))
        state = "normal" if self.schedule else "disabled"
        self.ttk.Button(c, text="Open study sessions", style="Go.TButton", state=state,
                        command=self.show_study).pack(anchor="w")
        if not self.schedule:
            self.ttk.Label(c, text="data/subset/study_tasks.json not found — run "
                                   "python -m annotool.data.make_study_tasks",
                           style="CardSub.TLabel").pack(anchor="w", pady=(8, 0))

        c = self._card(f)
        self.ttk.Label(c, text="Free annotation", style="H2.TLabel").pack(anchor="w")
        self.ttk.Label(c, text="Practice or demo on the dev split. Never counted as study data.",
                       style="CardSub.TLabel", wraplength=600, justify="left").pack(anchor="w", pady=(2, 10))
        row = self.ttk.Frame(c, style="Card.TFrame")
        row.pack(anchor="w")
        self.ttk.Button(row, text="SAM 2 assisted", style="Go.TButton",
                        command=lambda: self.start_free(SAM)).pack(side="left")
        self.ttk.Button(row, text="Manual polygon", style="Go.TButton",
                        command=lambda: self.start_free(POLYGON)).pack(side="left", padx=(10, 0))

        c = self._card(f)
        self.ttk.Label(c, text="Controls", style="H2.TLabel").pack(anchor="w")
        self.ttk.Label(c, text=self._controls_text(), style="CardSub.TLabel",
                       justify="left").pack(anchor="w", pady=(6, 0))

        self.ttk.Button(f, text="Quit", style="Flat.TButton",
                        command=self.root.destroy).pack(anchor="e", pady=(6, 0))

    @staticmethod
    def _controls_text() -> str:
        return ("SAM 2:   left click = positive · right click = negative · drag = box · "
                "m = cycle 3 candidate masks\n"
                "Polygon: left click = add vertex\n"
                "Both:    u = undo · r = reset · a / Enter = accept · s = skip · "
                "h = help · f = full-screen · q = save and quit")

    # ------------------------------------------------------------------ study screen
    def show_study(self) -> None:
        f = self._clear()
        f.pack(fill="both", expand=True)
        self._header(f, "User-study session",
                     "Each participant practises in both modes, then labels one set manually and "
                     "the other with the tool. Run the blocks top to bottom.", back=True)

        c = self._card(f)
        row = self.ttk.Frame(c, style="Card.TFrame")
        row.pack(fill="x")
        self.ttk.Label(row, text="Participant", style="H2.TLabel").pack(side="left", padx=(0, 12))
        self._pvar = self.tk.StringVar(value=self.participant)
        box = self.ttk.Combobox(row, textvariable=self._pvar, values=list(self.schedule),
                                state="readonly", width=8, font=("Segoe UI", 11))
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda _e: self._select_participant(self._pvar.get()))
        self.ttk.Label(c, text="One person is one participant. Do not reuse an id for a different "
                               "person, and do not run the same id twice for the same block.",
                       style="CardSub.TLabel", wraplength=600, justify="left").pack(anchor="w", pady=(10, 0))

        self._steps_host = self.ttk.Frame(f, style="Bg.TFrame")
        self._steps_host.pack(fill="both", expand=True)
        self._render_steps()

    def _select_participant(self, p: str) -> None:
        self.participant = p
        self._render_steps()

    def _render_steps(self) -> None:
        for w in self._steps_host.winfo_children():
            w.destroy()
        steps = self.schedule.get(self.participant, [])
        next_idx = None
        for i, (task_set, mode) in enumerate(steps):
            done, total = block_progress(self.sessions_dir, self.participant, task_set, mode,
                                         self.set_sizes.get(task_set, 0))
            if done < total and next_idx is None:
                next_idx = i

        for i, (task_set, mode) in enumerate(steps):
            total = self.set_sizes.get(task_set, 0)
            done, _ = block_progress(self.sessions_dir, self.participant, task_set, mode, total)
            c = self._card(self._steps_host, pady=(0, 8))
            row = self.ttk.Frame(c, style="Card.TFrame")
            row.pack(fill="x")

            name = ("Practice" if task_set == "practice" else f"Timed block — {task_set}")
            self.ttk.Label(row, text=f"{i + 1}.  {name}  ·  {MODE_LABEL[mode]}",
                           style="Step.TLabel").pack(side="left")

            if done >= total and total:
                self.ttk.Label(row, text=f"✓ done ({done}/{total})",
                               style="Good.TLabel").pack(side="right")
            elif i == next_idx:
                self.ttk.Button(row, text=(f"Resume ({done}/{total})" if done else f"Start ({total} objects)"),
                                style="Go.TButton",
                                command=lambda s=task_set, m=mode: self.start_study(s, m)).pack(side="right")
            else:
                self.ttk.Label(row, text=f"waiting ({done}/{total})",
                               style="CardSub.TLabel").pack(side="right")

        if next_idx is None and steps:
            c = self._card(self._steps_host, pady=(4, 8))
            self.ttk.Label(c, text=f"✓  {self.participant} has completed every block.",
                           style="Good.TLabel").pack(anchor="w")
            self.ttk.Label(c, text="Next: the participant fills the SUS questionnaire "
                                   "(docs/sus_questionnaire.md) and one row is added to "
                                   "outputs/study_sessions/sus.csv under this id.",
                           style="CardSub.TLabel", wraplength=600, justify="left").pack(anchor="w", pady=(6, 0))

    # ------------------------------------------------------------------ launching
    def start_study(self, task_set: str, mode: str) -> None:
        self._launch(mode=mode, task_set=task_set, annotator=self.participant,
                     tasks_file=str(STUDY_TASKS), out=STUDY_OUT, split=None,
                     title=f"{self.participant} — {task_set} — {MODE_LABEL[mode]}")

    def start_free(self, mode: str) -> None:
        self._launch(mode=mode, task_set=None, annotator="user", tasks_file=None, out=None,
                     split="dev", title=f"Free annotation — {MODE_LABEL[mode]}")

    def _launch(self, *, mode, task_set, annotator, tasks_file, out, split, title) -> None:
        self.show_loading(title, needs_model=(mode == SAM))
        job = dict(mode=mode, task_set=task_set, annotator=annotator, tasks_file=tasks_file,
                   out=out, split=split)
        threading.Thread(target=self._prepare, args=(job,), daemon=True).start()
        self.root.after(80, self._poll)

    def show_loading(self, title: str, needs_model: bool) -> None:
        f = self._clear()
        f.pack(fill="both", expand=True)
        self._header(f, "Preparing session", title)

        c = self._card(f)
        self._status = self.ttk.Label(c, text="Starting…", style="H2.TLabel")
        self._status.pack(anchor="w")
        self._detail = self.ttk.Label(c, text="", style="CardSub.TLabel", wraplength=600,
                                      justify="left")
        self._detail.pack(anchor="w", pady=(4, 12))
        self._bar = self.ttk.Progressbar(c, mode="indeterminate", length=560)
        self._bar.pack(anchor="w")
        self._bar.start(14)

        if needs_model:
            note = ("Loading the SAM 2.1 Hiera-Tiny checkpoint and computing the first image "
                    "embedding. On CPU this takes a few seconds and happens once per session — "
                    "after that every prompt is interactive. This window stays open until the "
                    "annotator appears.")
        else:
            note = "Loading the image subset. This window stays open until the annotator appears."
        self.ttk.Label(f, text=note, style="Sub.TLabel", wraplength=640,
                       justify="left").pack(anchor="w", pady=(14, 0))

    def _say(self, status: str, detail: str = "") -> None:
        self._queue.put(("status", status, detail))

    def _prepare(self, job: dict) -> None:
        """Heavy work off the UI thread: subset, task list, checkpoint, warm-up embedding."""
        try:
            from annotool.data.coco_io import CocoSubset
            from annotool.tool.annotate import load_tasks, tasks_from_split

            self._say("Loading image subset…", "Reading data/subset and the COCO annotations.")
            subset = CocoSubset(self.cfg)

            if job["split"]:
                tasks = tasks_from_split(subset, job["split"])
                set_name = f"free-{job['split']}"
                allow_toggle = job["mode"] == SAM
            else:
                tasks = load_tasks(self.cfg, job["tasks_file"], job["task_set"])
                set_name, allow_toggle = job["task_set"], False

            out_dir = ROOT / job["out"] if job["out"] else path_of(self.cfg, "sessions")
            out_dir.mkdir(parents=True, exist_ok=True)
            log_path = out_dir / f"{session_stem(job['annotator'], job['mode'], set_name)}.jsonl"
            done = done_ann_ids(log_path)
            tasks = [t for t in tasks if int(t["ann_id"]) not in done]
            if not tasks:
                self._queue.put(("done_nothing", log_path, None))
                return
            if done:
                self._say("Resuming…", f"{len(done)} objects already logged in {log_path.name}.")

            session = None
            if job["mode"] == SAM or allow_toggle:
                self._say("Loading SAM 2 checkpoint…",
                          "sam2.1_hiera_tiny.pt — this is the slow step, about 1-5 s on CPU.")
                from annotool.sam.predictor import SamSession
                session = SamSession(self.cfg, None)
                self._say("Computing the first embedding…",
                          "Warm-up only; it is not counted in any timing.")
                session.set_image(subset.load_image(int(tasks[0]["image_id"])))

            self._say("Opening the annotator…", "")
            self._queue.put(("ready", dict(subset=subset, session=session, tasks=tasks,
                                           set_name=set_name, allow_toggle=allow_toggle,
                                           log_path=log_path, **job), None))
        except Exception:
            self._queue.put(("error", traceback.format_exc(), None))

    def _poll(self) -> None:
        try:
            kind, a, b = self._queue.get_nowait()
        except queue.Empty:
            self.root.after(80, self._poll)
            return

        if kind == "status":
            self._status.configure(text=a)
            self._detail.configure(text=b)
            self.root.after(80, self._poll)
        elif kind == "ready":
            self._bar.stop()
            self._pending = a
            self.root.after(60, self._run_session)
        elif kind == "done_nothing":
            self._bar.stop()
            export_coco_results(a) if Path(a).exists() else None
            self.show_message("Nothing left to annotate",
                              "Every object in this block is already logged.", good=True)
        elif kind == "error":
            self._bar.stop()
            self.show_message("Could not start the session", a, good=False)

    def _run_session(self) -> None:
        """OpenCV must own the main thread, so hide the launcher rather than destroying it."""
        job, self._pending = self._pending, None
        from annotool.tool.annotate import AnnotationApp

        self.root.withdraw()
        n_done, err = 0, None
        try:
            with SessionLogger(job["log_path"]) as logger:
                app = AnnotationApp(self.cfg, job["subset"], job["session"], job["tasks"],
                                    job["mode"], job["set_name"], job["annotator"], logger,
                                    job["allow_toggle"])
                app.run()
                n_done = app.n_done
            export_coco_results(job["log_path"])
        except Exception:
            err = traceback.format_exc()
        finally:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass
            self.root.deiconify()
            self.root.lift()

        if err:
            self.show_message("The session ended with an error", err, good=False)
        else:
            self.schedule, self.set_sizes = load_schedule()
            self.show_message(
                f"Saved — {n_done} object{'' if n_done == 1 else 's'} logged",
                f"Written to {Path(job['log_path']).name} and exported as COCO results.",
                good=True, study=job["out"] == STUDY_OUT)

    # ------------------------------------------------------------------ result screen
    def show_message(self, title: str, detail: str, *, good: bool, study: bool = False) -> None:
        f = self._clear()
        f.pack(fill="both", expand=True)
        self._header(f, "Session finished" if good else "Problem", "")
        c = self._card(f)
        self.ttk.Label(c, text=title, style="Good.TLabel" if good else "Warn.TLabel").pack(anchor="w")
        box = self.ttk.Frame(c, style="Card.TFrame")
        box.pack(fill="both", expand=True, pady=(8, 0))
        txt = self.tk.Text(box, height=14 if not good else 3, wrap="none" if not good else "word",
                           bd=0, background=CARD, foreground=MUTED,
                           font=("Consolas", 9) if not good else ("Segoe UI", 10))
        # a truncated traceback hides the actual error, so errors get real scrollbars
        ysb = self.ttk.Scrollbar(box, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=ysb.set)
        if not good:
            xsb = self.ttk.Scrollbar(c, orient="horizontal", command=txt.xview)
            txt.configure(xscrollcommand=xsb.set)
            xsb.pack(fill="x", side="bottom")
            ysb.pack(side="right", fill="y")
        txt.pack(side="left", fill="both", expand=True)
        txt.insert("1.0", detail)
        txt.see("end" if not good else "1.0")
        txt.configure(state="disabled")
        if not good:
            self.ttk.Button(c, text="Copy error", style="Flat.TButton",
                            command=lambda: (self.root.clipboard_clear(),
                                             self.root.clipboard_append(detail))).pack(anchor="w",
                                                                                       pady=(8, 0))

        row = self.ttk.Frame(f, style="Bg.TFrame")
        row.pack(anchor="w", pady=(14, 0))
        if study:
            self.ttk.Button(row, text="Back to study sessions", style="Go.TButton",
                            command=self.show_study).pack(side="left")
        self.ttk.Button(row, text="Main menu", style="Flat.TButton",
                        command=self.show_main).pack(side="left", padx=(10, 0))

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    try:
        Launcher(args.config).run()
    except Exception as exc:                       # headless / no display
        sys.exit(f"Could not start the launcher: {exc}")


if __name__ == "__main__":
    main()
