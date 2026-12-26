"""Reproducibility & tests dashboard (Phase 3).

Runs the full pytest suite (JUnit XML), evaluates every reproducibility gate live, and renders a
two-panel figure:
  left  : passed tests per test file
  right : reproducibility / artifact-integrity scorecard

Usage:  python -m annotool.eval.plot_reproducibility [--samples-dir /workspace/sam2_run_samples]
Writes outputs/figures/m3_reproducibility_dashboard.png and copies it to report/figures/.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
M3_CSVS = ["outputs/auto_eval_m3/test/per_instance.csv", "outputs/ablations/a1_prompts.csv",
           "outputs/ablations/a2_multimask.csv", "outputs/ablations/a3_tiny.csv",
           "outputs/ablations/a3_small.csv", "outputs/ablations/a4_morphology.csv"]
PHASE2_FILES = ["outputs/auto_eval/test/per_instance.csv", "outputs/auto_eval/test/embed_times.csv",
                "outputs/auto_eval/test/run_meta.json", "outputs/auto_eval/test/done_images.txt",
                "outputs/tables/m2_main.csv", "outputs/tables/m2_main.tex", "outputs/tables/m2_noc.csv",
                "outputs/tables/m2_by_size.csv", "outputs/tables/m2_latency.csv"]


def run_pytest() -> tuple[dict[str, dict[str, int]], float, str]:
    with tempfile.TemporaryDirectory() as td:
        xml = Path(td) / "junit.xml"
        env = dict(os.environ, MPLBACKEND="Agg")
        proc = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", f"--junitxml={xml}"],
                              cwd=ROOT, capture_output=True, text=True, env=env)
        out = proc.stdout
        per_file: dict[str, dict[str, int]] = {}
        root = ET.parse(xml).getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        runtime = float(suite.get("time", 0.0))
        for tc in suite.iter("testcase"):
            cls = tc.get("classname", "")
            parts = cls.split(".") if cls else ["tests"]
            mod = "/".join(parts[:-1] + [parts[-1]]) if len(parts) > 1 else parts[0]
            if not mod.endswith("test") and "test_" not in parts[-1]:
                mod = "/".join(parts)
            fname = mod.replace(".", "/") + ".py"
            d = per_file.setdefault(fname, {"passed": 0, "failed": 0, "skipped": 0})
            if tc.find("failure") is not None or tc.find("error") is not None:
                d["failed"] += 1
            elif tc.find("skipped") is not None:
                d["skipped"] += 1
            else:
                d["passed"] += 1
    summary = [ln for ln in out.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    return per_file, runtime, (summary[-1].strip("= ") if summary else "")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gates() -> list[tuple[str, bool, str]]:
    g: list[tuple[str, bool, str]] = []
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    m = re.search(r"sam2\.git@([^\s#]+)", req, re.IGNORECASE)
    ok = bool(m) and m.group(1) == SAM2_COMMIT
    g.append(("SAM 2 pinned to commit 2b90b9f5... (not @main)", ok, m.group(1)[:12] if m else "missing"))

    lock = ROOT / "requirements.lock.txt"
    lt = lock.read_text(encoding="utf-8") if lock.exists() else ""
    ok = lock.exists() and "torch==2.5.1" in lt and "opencv-python==4.10.0.84" in lt
    g.append(("requirements.lock.txt (torch 2.5.1, opencv 4.10.0.84)", ok, f"{len(lt.splitlines())} pkgs"))

    env = ROOT / "outputs/env.txt"
    et = env.read_text(encoding="utf-8") if env.exists() else ""
    ok = env.exists() and "Python version" in et and "torch" in et and "configs/default.yaml" in et
    g.append(("outputs/env.txt environment + SHA-256 report", ok, ""))

    files = ["scripts/run_all.sh", "scripts/run_all.ps1", "scripts/env_report.py"]
    g.append(("scripts/run_all.sh + run_all.ps1 + env_report.py", all((ROOT / f).is_file() for f in files), ""))
    files = ["setup.sh", "setup.ps1", "run.sh", "run.ps1", "QUICKSTART_README.md"]
    g.append(("setup/run scripts (.sh/.ps1) + QUICKSTART_README.md", all((ROOT / f).is_file() for f in files), ""))
    files = ["Dockerfile", ".dockerignore", ".github/workflows/ci.yml"]
    g.append(("Dockerfile + .dockerignore + GitHub Actions CI", all((ROOT / f).is_file() for f in files), ""))

    import yaml
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    g.append(("Tool opens full-screen by default (f toggles)", bool(cfg["tool"].get("fullscreen", True)), ""))

    for rel in M3_CSVS:
        p = ROOT / rel
        label = rel.replace("outputs/", "").replace("auto_eval_m3/test/", "").replace("ablations/", "")
        if not p.exists():
            g.append((f"{label}: 350 images / 828 instances / 0 NaN", False, "missing"))
            continue
        df = pd.read_csv(p)
        ni, na = df["image_id"].nunique(), df["ann_id"].nunique()
        nan = int(df[["iou", "boundary_iou"]].isna().sum().sum())
        g.append((f"{label}: 350 images / 828 instances / 0 NaN", ni == 350 and na == 828 and nan == 0,
                  f"{ni} / {na} / {nan}"))

    tabs = sorted((ROOT / "outputs/tables").glob("m3_*.tex"))
    synced = [t for t in tabs if (ROOT / "report/tables" / t.name).exists()
              and _sha(t) == _sha(ROOT / "report/tables" / t.name)]
    g.append(("outputs/tables/m3_*.tex == report/tables/", bool(tabs) and len(synced) == len(tabs),
              f"{len(synced)}/{len(tabs)}"))
    figs = sorted((ROOT / "outputs/figures").glob("m3_*.png"))
    nonempty = [f for f in figs if f.stat().st_size > 0]
    g.append(("outputs/figures/m3_*.png present and non-empty", bool(figs) and len(nonempty) == len(figs),
              f"{len(nonempty)}/{len(figs)}"))

    demos = list((ROOT / "outputs/sessions").glob("*demo*"))
    g.append(("0 scratch *demo* files in outputs/sessions/", not demos, f"{len(demos)}"))

    missing = [f for f in PHASE2_FILES if not (ROOT / f).exists()]
    logs = list((ROOT / "outputs/sessions").glob("A[123]_*.jsonl"))
    changed = []
    try:
        r = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", "outputs/auto_eval/test", "outputs/tables",
                            "outputs/sessions"], cwd=ROOT, capture_output=True, text=True, timeout=20)
        changed = [ln for ln in r.stdout.splitlines() if "/m2_" in ln or "auto_eval/test" in ln or "/sessions/A" in ln]
    except Exception:
        pass
    ok = not missing and len(logs) == 8 and not changed
    g.append(("Phase 2 raw results (auto_eval/test, m2_*, A1..A3) untouched", ok, f"{len(logs)} logs"))
    return g


def draw(per_file, runtime, summary, gate_list, out: Path) -> None:
    files = sorted(per_file)
    n = len(files)
    total_pass = sum(d["passed"] for d in per_file.values())
    total_fail = sum(d["failed"] for d in per_file.values())
    total_skip = sum(d["skipped"] for d in per_file.values())

    fig = plt.figure(figsize=(20, 11), dpi=130, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], left=0.13, right=0.985, top=0.86, bottom=0.08, wspace=0.32)
    status_ok = total_fail == 0 and all(ok for _, ok, _ in gate_list)
    fig.suptitle("Phase 3 — Reproducibility & Tests Dashboard", fontsize=24, fontweight="bold", y=0.965)
    fig.text(0.5, 0.915, f"{total_pass} passed · {total_fail} failed · {total_skip} skipped · "
             f"{runtime:.1f} s   |   gates passed: {sum(ok for _, ok, _ in gate_list)}/{len(gate_list)}"
             f"   |   {'ALL CHECKS PASSED' if status_ok else 'SOME CHECKS FAILED'}",
             ha="center", fontsize=15, color="#1b7f3b" if status_ok else "#b3261e", fontweight="bold")

    # ---- left: tests per file
    ax = fig.add_subplot(gs[0, 0])
    ypos = list(range(n))[::-1]
    passed = [per_file[f]["passed"] for f in files]
    failed = [per_file[f]["failed"] for f in files]
    colors = ["#2e9e4f" if fd == 0 else "#d23b30" for fd in failed]
    ax.barh(ypos, passed, color=colors, edgecolor="white", height=0.72)
    ax.barh(ypos, failed, left=passed, color="#d23b30", height=0.72)
    xmax = max(passed + [1])
    for y, f in zip(ypos, files):
        d = per_file[f]
        txt = f"{d['passed']} passed" + (f", {d['failed']} failed" if d["failed"] else "") + \
              (f", {d['skipped']} skipped" if d["skipped"] else "")
        ax.text(d["passed"] + xmax * 0.02, y, txt, va="center", fontsize=11, color="#222")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f.replace("tests/", "") for f in files], fontsize=11.5)
    ax.set_xlim(0, xmax * 1.38)
    ax.set_xlabel("tests passed", fontsize=12)
    ax.set_title(f"Test suite by file: {total_pass} passed, {total_fail} failed ({runtime:.1f} s)",
                 fontsize=15, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    # ---- right: scorecard
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    m = len(gate_list)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.5, m + 0.6)
    ax2.set_title("Reproducibility & artifact integrity gates", fontsize=15, fontweight="bold", pad=12)
    for i, (label, ok, detail) in enumerate(gate_list):
        y = m - 1 - i
        if i % 2 == 0:
            ax2.add_patch(plt.Rectangle((0, y - 0.5), 1, 1, color="#f3f6f4", zorder=0))
        col = "#1b7f3b" if ok else "#b3261e"
        ax2.scatter([0.035], [y], s=420, color=col, zorder=2)
        if ok:  # check mark drawn from lines (font independent)
            ax2.plot([0.024, 0.032, 0.047], [y, y - 0.13, y + 0.15], color="white", lw=2.6, zorder=3,
                     solid_capstyle="round")
        else:
            ax2.plot([0.026, 0.044], [y - 0.15, y + 0.15], color="white", lw=2.6, zorder=3)
            ax2.plot([0.026, 0.044], [y + 0.15, y - 0.15], color="white", lw=2.6, zorder=3)
        ax2.text(0.075, y, label, va="center", fontsize=12, color="#1a1a1a")
        ax2.text(0.985, y, ("PASS" if ok else "FAIL") + (f"  ({detail})" if detail else ""), va="center",
                 ha="right", fontsize=11.5, color=col, fontweight="bold")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples-dir", default="/workspace/sam2_run_samples")
    args = ap.parse_args()
    per_file, runtime, summary = run_pytest()
    gate_list = gates()
    out = ROOT / "outputs/figures/m3_reproducibility_dashboard.png"
    draw(per_file, runtime, summary, gate_list, out)
    (ROOT / "report/figures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, ROOT / "report/figures" / out.name)
    sd = Path(args.samples_dir)
    if sd.parent.exists():
        sd.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, sd / out.name)
    print(f"pytest: {summary}")
    for label, ok, detail in gate_list:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label} {detail}")
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
