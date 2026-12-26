"""Phase 3 Ablation Studies (A1-A4) on the COCO subset split.

Ablations:
  A1 (a1_prompts.csv)    Prompt type: 1-click, 3-clicks, 5-clicks, box, box+1 click, box+2 clicks.
  A2 (a2_multimask.csv)  Click-1 multimask selection: single_mask vs multimask_best_score vs multimask_oracle ('m').
  A3 (a3_<model>.csv)    Checkpoint size: sam2.1_hiera_tiny vs sam2.1_hiera_small (separate subprocesses for clean RAM/latency).
  A4 (a4_morphology.csv) Morphological post-processing off vs on (raw, open, close, fill_holes, largest_cc, full_pipeline)
                         on SAM 2 box and 3-click masks.

Usage:
  python -m annotool.eval.ablations --ablation tiny_all --split test
  python -m annotool.eval.ablations --ablation a3 --model sam2.1_hiera_small --split test
  python -m annotool.eval.ablations --ablation tables
  python -m annotool.eval.ablations --ablation a1|a2|a3|a4 --split test [--model sam2.1_hiera_tiny]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
try:
    import resource
except ImportError:  # the resource module is Unix-only (not available on Windows)
    resource = None
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from annotool.config import load_config, path_of, set_seed
from annotool.data.coco_io import CocoSubset, bbox_xyxy
from annotool.eval.metrics import (
    DEFAULT_DILATION_RATIO,
    bootstrap_ci,
    boundary_iou,
    first_click_point,
    iou,
)
from annotool.eval.report_utils import fmt, fmt_ci, save_table, to_booktabs
from annotool.eval.simulate_clicks import next_click, run_clicks
from annotool.postprocess import (
    PostprocessConfig,
    fill_holes,
    keep_largest_component,
    morph_close,
    morph_open,
    postprocess_mask,
)

A1_VARIANTS = ("click_1", "click_3", "click_5", "box_only", "box_plus_1click", "box_plus_2clicks")
A1_LABELS = {
    "click_1": "1 click",
    "click_3": "3 clicks",
    "click_5": "5 clicks",
    "box_only": "Box only",
    "box_plus_1click": "Box + 1 click",
    "box_plus_2clicks": "Box + 2 clicks",
}

A2_VARIANTS = ("single_mask", "multimask_best_score", "multimask_oracle")
A2_LABELS = {
    "single_mask": "Single mask (multimask=False)",
    "multimask_best_score": "Multimask (model best score)",
    "multimask_oracle": "Multimask (oracle best of 3 / 'm')",
}

A3_VARIANTS = ("box", "click_1", "click_3", "click_5")
A3_LABELS = {
    "box": "Box",
    "click_1": "1 click",
    "click_3": "3 clicks",
    "click_5": "5 clicks",
}

A4_VARIANTS = (
    "raw",
    "open_only",
    "close_only",
    "fill_holes_only",
    "largest_cc_only",
    "full_pipeline",
)
A4_LABELS = {
    "raw": "Raw (no post-processing)",
    "open_only": "Opening (3x3)",
    "close_only": "Closing (3x3)",
    "fill_holes_only": "Fill holes",
    "largest_cc_only": "Largest component",
    "full_pipeline": "Full pipeline (open->close->holes->LCC)",
}


def model_short_name(model_name: str) -> str:
    """Short filename tag for a checkpoint key (e.g. sam2.1_hiera_tiny -> tiny)."""
    if "tiny" in model_name:
        return "tiny"
    if "small" in model_name:
        return "small"
    return model_name.replace(".", "_").replace("/", "_")


def peak_rss_mb() -> float:
    """Peak resident set size of the current process in MiB (OS-aware)."""
    if resource is not None:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        try:
            get_mem = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        except OSError:  # GetProcessMemoryInfo lives in kernel32 (K32GetProcessMemoryInfo) on newer Windows
            get_mem = kernel32.K32GetProcessMemoryInfo
        get_mem.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        get_mem.restype = wintypes.BOOL
        if get_mem(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
    return 0.0


def _append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def _run_box_plus_clicks(
    session,
    box: np.ndarray,
    gt: np.ndarray,
    p_box=None,
    n_extra_clicks: int = 2,
) -> list[tuple[str, np.ndarray, float]]:
    """Run box_only, box_plus_1click, ..., box_plus_<n>clicks feeding previous mask logits."""
    if p_box is None:
        p_box = session.predict(box=box, multimask=False)
    mask = p_box.masks[0]
    logits = p_box.logits[0]
    out: list[tuple[str, np.ndarray, float]] = [("box_only", mask, float(p_box.seconds))]

    pts: list[tuple[int, int]] = []
    lbs: list[int] = []
    for step in range(1, n_extra_clicks + 1):
        name = f"box_plus_{step}click" if step == 1 else f"box_plus_{step}clicks"
        click = next_click(mask, gt)
        if click is None:
            out.append((name, mask, 0.0))
        else:
            x, y, label = click
            pts.append((x, y))
            lbs.append(label)
            p = session.predict(points=pts, labels=lbs, box=box, mask_input=logits, multimask=False)
            mask = p.masks[0]
            logits = p.logits[0]
            out.append((name, mask, float(p.seconds)))
    return out


def eval_a1_instance(
    session,
    gt: np.ndarray,
    box: np.ndarray,
    base: dict[str, Any],
    dilation_ratio: float = DEFAULT_DILATION_RATIO,
    click_run=None,
    p_box=None,
) -> list[dict[str, Any]]:
    """A1: Prompt type ablation on a single instance."""
    if click_run is None:
        click_run = run_clicks(session, gt, max_clicks=5, feed_logits=True, keep_masks_at=(1, 3, 5))
    rows: list[dict[str, Any]] = []
    for k in (1, 3, 5):
        m = click_run.masks_at[k]
        rows.append({
            **base,
            "variant": f"click_{k}",
            "iou": float(click_run.ious[k - 1]),
            "boundary_iou": boundary_iou(m, gt, dilation_ratio),
            "decoder_s": float(click_run.latencies[k - 1]),
        })
    for variant, m, sec in _run_box_plus_clicks(session, box, gt, p_box=p_box, n_extra_clicks=2):
        rows.append({
            **base,
            "variant": variant,
            "iou": iou(m, gt),
            "boundary_iou": boundary_iou(m, gt, dilation_ratio),
            "decoder_s": sec,
        })
    return rows


def eval_a2_instance(
    session,
    gt: np.ndarray,
    base: dict[str, Any],
    dilation_ratio: float = DEFAULT_DILATION_RATIO,
) -> list[dict[str, Any]]:
    """A2: Click-1 multimask selection ablation on a single instance."""
    pt = first_click_point(gt)
    p_single = session.predict(points=[pt], labels=[1], multimask=False)
    p_multi = session.predict(points=[pt], labels=[1], multimask=True)

    best_idx = p_multi.best
    ious_multi = [iou(m, gt) for m in p_multi.masks]
    oracle_idx = int(np.argmax(ious_multi))

    return [
        {
            **base,
            "variant": "single_mask",
            "iou": iou(p_single.masks[0], gt),
            "boundary_iou": boundary_iou(p_single.masks[0], gt, dilation_ratio),
            "score": float(p_single.scores[0]),
            "chosen_idx": 0,
        },
        {
            **base,
            "variant": "multimask_best_score",
            "iou": float(ious_multi[best_idx]),
            "boundary_iou": boundary_iou(p_multi.masks[best_idx], gt, dilation_ratio),
            "score": float(p_multi.scores[best_idx]),
            "chosen_idx": int(best_idx),
        },
        {
            **base,
            "variant": "multimask_oracle",
            "iou": float(ious_multi[oracle_idx]),
            "boundary_iou": boundary_iou(p_multi.masks[oracle_idx], gt, dilation_ratio),
            "score": float(p_multi.scores[oracle_idx]),
            "chosen_idx": int(oracle_idx),
        },
    ]


def eval_a3_instance(
    session,
    gt: np.ndarray,
    box: np.ndarray,
    base: dict[str, Any],
    model_name: str,
    embed_s: float,
    dilation_ratio: float = DEFAULT_DILATION_RATIO,
    click_run=None,
    p_box=None,
) -> list[dict[str, Any]]:
    """A3: Checkpoint size ablation on a single instance (box, click_1, click_3, click_5)."""
    if p_box is None:
        p_box = session.predict(box=box, multimask=False)
    if click_run is None:
        click_run = run_clicks(session, gt, max_clicks=5, feed_logits=True, keep_masks_at=(1, 3, 5))

    rows: list[dict[str, Any]] = [
        {
            **base,
            "model": model_name,
            "variant": "box",
            "iou": iou(p_box.masks[0], gt),
            "boundary_iou": boundary_iou(p_box.masks[0], gt, dilation_ratio),
            "decoder_ms": float(p_box.seconds) * 1000.0,
            "embed_s": float(embed_s),
        }
    ]
    for k in (1, 3, 5):
        m = click_run.masks_at[k]
        rows.append({
            **base,
            "model": model_name,
            "variant": f"click_{k}",
            "iou": float(click_run.ious[k - 1]),
            "boundary_iou": boundary_iou(m, gt, dilation_ratio),
            "decoder_ms": float(click_run.latencies[k - 1]) * 1000.0,
            "embed_s": float(embed_s),
        })
    return rows


def apply_a4_variants(mask: np.ndarray, kernel_size: int = 3) -> dict[str, np.ndarray]:
    """Apply all 6 A4 morphological post-processing variants to a raw binary mask."""
    raw = np.asarray(mask, dtype=bool)
    return {
        "raw": raw,
        "open_only": morph_open(raw, kernel_size=kernel_size),
        "close_only": morph_close(raw, kernel_size=kernel_size),
        "fill_holes_only": fill_holes(raw),
        "largest_cc_only": keep_largest_component(raw),
        "full_pipeline": postprocess_mask(
            raw, open_k=kernel_size, close_k=kernel_size, do_fill_holes=True, largest_cc=True
        ),
    }


def eval_a4_instance(
    gt: np.ndarray,
    masks_by_prompt: dict[str, np.ndarray],
    base: dict[str, Any],
    kernel_size: int = 3,
    dilation_ratio: float = DEFAULT_DILATION_RATIO,
) -> list[dict[str, Any]]:
    """A4: Morphological post-processing ablation on raw masks for each prompt ('box', 'click_3')."""
    rows: list[dict[str, Any]] = []
    for prompt, raw_mask in masks_by_prompt.items():
        for variant, proc in apply_a4_variants(raw_mask, kernel_size=kernel_size).items():
            rows.append({
                **base,
                "prompt": prompt,
                "variant": variant,
                "iou": iou(proc, gt),
                "boundary_iou": boundary_iou(proc, gt, dilation_ratio),
            })
    return rows


def eval_tiny_all_image(
    subset,
    session,
    image_id: int,
    model_name: str,
    dilation_ratio: float = DEFAULT_DILATION_RATIO,
    kernel_size: int = 3,
) -> tuple[list[dict], list[dict], list[dict], list[dict], float]:
    """Single-pass Tiny runner: embed image_id once and evaluate A1, A2, A3-tiny, and A4."""
    img = subset.load_image(image_id)
    embed_s = float(session.set_image(img))
    a1_rows, a2_rows, a3_rows, a4_rows = [], [], [], []
    for ann_id in subset.ann_ids(image_id):
        ann = subset.ann(ann_id)
        gt = subset.gt_mask(ann_id)
        box = bbox_xyxy(ann)
        base = {
            "image_id": int(image_id),
            "ann_id": int(ann_id),
            "category": subset.category_name(ann["category_id"]),
            "area": float(ann["area"]),
        }
        p_box = session.predict(box=box, multimask=False)
        click_run = run_clicks(session, gt, max_clicks=5, feed_logits=True, keep_masks_at=(1, 3, 5))

        a1_rows.extend(eval_a1_instance(session, gt, box, base, dilation_ratio, click_run=click_run, p_box=p_box))
        a2_rows.extend(eval_a2_instance(session, gt, base, dilation_ratio))
        a3_rows.extend(
            eval_a3_instance(session, gt, box, base, model_name, embed_s, dilation_ratio,
                             click_run=click_run, p_box=p_box)
        )
        a4_rows.extend(
            eval_a4_instance(
                gt,
                {"box": p_box.masks[0], "click_3": click_run.masks_at[3]},
                base,
                kernel_size=kernel_size,
                dilation_ratio=dilation_ratio,
            )
        )
    return a1_rows, a2_rows, a3_rows, a4_rows, embed_s


def _write_a3_meta(
    meta_path: Path,
    model_name: str,
    split: str,
    a3_csv: Path,
    load_seconds: float,
) -> dict[str, Any]:
    df = pd.read_csv(a3_csv)
    per_img_embed = df.groupby("image_id")["embed_s"].first()
    dec = df["decoder_ms"]
    dec_pos = dec[dec > 0]
    meta = {
        "model": model_name,
        "split": split,
        "n_images": int(df["image_id"].nunique()),
        "n_instances": int(df["ann_id"].nunique()),
        "load_seconds": round(float(load_seconds), 4),
        "embed_mean_s": round(float(per_img_embed.mean()), 6),
        "embed_median_s": round(float(per_img_embed.median()), 6),
        "decoder_mean_ms": round(float(dec_pos.mean()), 4) if len(dec_pos) else 0.0,
        "decoder_median_ms": round(float(dec_pos.median()), 4) if len(dec_pos) else 0.0,
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(),
        },
        "updated": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# --------------------------------------------------------------------------- Summary tables
def build_a1_table(df: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    rows = []
    for v in A1_VARIANTS:
        sub = df[df["variant"] == v]
        if sub.empty:
            continue
        m, lo, hi = bootstrap_ci(sub["iou"].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed)
        bm, blo, bhi = bootstrap_ci(
            sub["boundary_iou"].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed
        )
        dec_pos = sub["decoder_s"][sub["decoder_s"] > 0]
        rows.append({
            "Prompt": A1_LABELS[v],
            "n": int(len(sub)),
            "mIoU [95% CI]": fmt_ci(m, lo, hi),
            "mBIoU [95% CI]": fmt_ci(bm, blo, bhi),
            "IoU>=0.85 (%)": fmt(100.0 * float((sub["iou"] >= 0.85).mean()), 1),
            "Decoder (ms)": fmt(1000.0 * float(dec_pos.mean()), 1) if len(dec_pos) else "0.0",
        })
    return pd.DataFrame(rows)


def build_a2_table(df: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    rows = []
    for v in A2_VARIANTS:
        sub = df[df["variant"] == v]
        if sub.empty:
            continue
        m, lo, hi = bootstrap_ci(sub["iou"].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed)
        bm, blo, bhi = bootstrap_ci(
            sub["boundary_iou"].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed
        )
        rows.append({
            "Strategy": A2_LABELS[v],
            "n": int(len(sub)),
            "mIoU [95% CI]": fmt_ci(m, lo, hi),
            "mBIoU [95% CI]": fmt_ci(bm, blo, bhi),
            "IoU>=0.85 (%)": fmt(100.0 * float((sub["iou"] >= 0.85).mean()), 1),
            "Mean Score": fmt(float(sub["score"].mean()), 3),
        })
    return pd.DataFrame(rows)


def build_a3_table(
    tiny_df: pd.DataFrame,
    small_df: pd.DataFrame,
    tiny_meta: dict[str, Any] | None = None,
    small_meta: dict[str, Any] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    rows = []
    for label, df, meta in (
        ("Hiera-Tiny", tiny_df, tiny_meta or {}),
        ("Hiera-Small", small_df, small_meta or {}),
    ):
        if df is None or df.empty:
            continue
        per_img = df.groupby("image_id")["embed_s"].first()
        embed_ms = 1000.0 * float(meta.get("embed_mean_s", per_img.mean()))
        rss = meta.get("peak_rss_mb")
        for v in A3_VARIANTS:
            sub = df[df["variant"] == v]
            if sub.empty:
                continue
            m, lo, hi = bootstrap_ci(
                sub["iou"].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed
            )
            bm, blo, bhi = bootstrap_ci(
                sub["boundary_iou"].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed
            )
            dec_pos = sub["decoder_ms"][sub["decoder_ms"] > 0]
            rows.append({
                "Model": label,
                "Prompt": A3_LABELS[v],
                "n": int(len(sub)),
                "mIoU [95% CI]": fmt_ci(m, lo, hi),
                "mBIoU [95% CI]": fmt_ci(bm, blo, bhi),
                "Embed (ms/img)": fmt(embed_ms, 1),
                "Decoder (ms)": fmt(float(dec_pos.mean()), 1) if len(dec_pos) else "0.0",
                "Peak RAM (MB)": fmt(float(rss), 0) if rss is not None else "--",
            })
    return pd.DataFrame(rows)


def build_a4_table(df: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    rows = []
    for prompt in ("box", "click_3"):
        p_df = df[df["prompt"] == prompt]
        if p_df.empty:
            continue
        raw_sub = p_df[p_df["variant"] == "raw"]
        raw_iou = float(raw_sub["iou"].mean()) if len(raw_sub) else float("nan")
        raw_biou = float(raw_sub["boundary_iou"].mean()) if len(raw_sub) else float("nan")
        prompt_label = "SAM 2 (box)" if prompt == "box" else "SAM 2 (3 clicks)"
        for v in A4_VARIANTS:
            sub = p_df[p_df["variant"] == v]
            if sub.empty:
                continue
            m, lo, hi = bootstrap_ci(
                sub["iou"].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed
            )
            bm, blo, bhi = bootstrap_ci(
                sub["boundary_iou"].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed
            )
            d_iou = m - raw_iou
            d_biou = bm - raw_biou
            rows.append({
                "Base Mask": prompt_label,
                "Post-processing": A4_LABELS[v],
                "n": int(len(sub)),
                "mIoU [95% CI]": fmt_ci(m, lo, hi),
                "Delta mIoU": "--" if v == "raw" else f"{d_iou:+.4f}",
                "mBIoU [95% CI]": fmt_ci(bm, blo, bhi),
                "Delta mBIoU": "--" if v == "raw" else f"{d_biou:+.4f}",
            })
    return pd.DataFrame(rows)


def generate_all_tables(
    abl_dir: Path,
    tables_dir: Path,
    report_dir: Path | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[Path]:
    """Build and save m3_ablation_a1..a4 CSV & LaTeX tables for every completed ablation."""
    written: list[Path] = []
    ci_note = (
        rf"95\% cluster-bootstrap CIs over images ({n_boot} resamples, seed {seed}). "
        r"Boundary IoU uses dilation ratio 0.02 (2\% of image diagonal)."
    )

    p1 = abl_dir / "a1_prompts.csv"
    if p1.exists():
        df1 = pd.read_csv(p1)
        t1 = build_a1_table(df1, n_boot=n_boot, seed=seed)
        tex1 = to_booktabs(
            t1,
            caption="Ablation A1: Prompt type comparison on COCO test split (SAM 2.1 Hiera-Tiny).",
            label="tab:m3_ablation_a1",
            notes=ci_note,
        )
        save_table(t1, tex1, tables_dir, "m3_ablation_a1", report_dir)
        written.extend([tables_dir / "m3_ablation_a1.csv", tables_dir / "m3_ablation_a1.tex"])

    p2 = abl_dir / "a2_multimask.csv"
    if p2.exists():
        df2 = pd.read_csv(p2)
        t2 = build_a2_table(df2, n_boot=n_boot, seed=seed)
        tex2 = to_booktabs(
            t2,
            caption="Ablation A2: Click-1 multimask candidate selection on COCO test split (SAM 2.1 Hiera-Tiny).",
            label="tab:m3_ablation_a2",
            notes=ci_note,
        )
        save_table(t2, tex2, tables_dir, "m3_ablation_a2", report_dir)
        written.extend([tables_dir / "m3_ablation_a2.csv", tables_dir / "m3_ablation_a2.tex"])

    p3_t, p3_s = abl_dir / "a3_tiny.csv", abl_dir / "a3_small.csv"
    if p3_t.exists() and p3_s.exists():
        df3_t, df3_s = pd.read_csv(p3_t), pd.read_csv(p3_s)
        m3_t = json.loads((abl_dir / "a3_tiny_meta.json").read_text(encoding="utf-8")) if (abl_dir / "a3_tiny_meta.json").exists() else None
        m3_s = json.loads((abl_dir / "a3_small_meta.json").read_text(encoding="utf-8")) if (abl_dir / "a3_small_meta.json").exists() else None
        t3 = build_a3_table(df3_t, df3_s, m3_t, m3_s, n_boot=n_boot, seed=seed)
        tex3 = to_booktabs(
            t3,
            caption="Ablation A3: Checkpoint size comparison (Hiera-Tiny vs.\\ Hiera-Small) measured in separate CPU processes.",
            label="tab:m3_ablation_a3",
            notes=ci_note + " Peak RAM is process ru\\_maxrss in MiB.",
        )
        save_table(t3, tex3, tables_dir, "m3_ablation_a3", report_dir)
        written.extend([tables_dir / "m3_ablation_a3.csv", tables_dir / "m3_ablation_a3.tex"])

    p4 = abl_dir / "a4_morphology.csv"
    if p4.exists():
        df4 = pd.read_csv(p4)
        t4 = build_a4_table(df4, n_boot=n_boot, seed=seed)
        tex4 = to_booktabs(
            t4,
            caption="Ablation A4: Morphological post-processing (3x3 elliptical kernel) on SAM 2 masks.",
            label="tab:m3_ablation_a4",
            notes=ci_note + " Deltas are relative to Raw.",
        )
        save_table(t4, tex4, tables_dir, "m3_ablation_a4", report_dir)
        written.extend([tables_dir / "m3_ablation_a4.csv", tables_dir / "m3_ablation_a4.tex"])

    return written


# --------------------------------------------------------------------------- CLI
def _load_done(path: Path) -> set[int]:
    return {int(x) for x in path.read_text(encoding="utf-8").split()} if path.exists() else set()


def _mark_done(path: Path, image_id: int) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{image_id}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--ablation", required=True, choices=["tiny_all", "a1", "a2", "a3", "a4", "tables"])
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--model", default=None, help="checkpoint key in configs/default.yaml")
    ap.add_argument("--limit-images", type=int, default=None)
    ap.add_argument("--out", default=None, help="output folder (default outputs/ablations)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)
    dilation_ratio = float(cfg["eval"].get("boundary_dilation_ratio", DEFAULT_DILATION_RATIO))
    kernel_size = int(cfg.get("postprocess", {}).get("open_kernel", 3))
    n_boot = int(cfg["eval"].get("bootstrap", 1000))

    abl_dir = Path(args.out) if args.out else path_of(cfg, "outputs") / "ablations"
    abl_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = path_of(cfg, "tables")
    report_dir = path_of(cfg, "report")

    if args.ablation == "tables":
        written = generate_all_tables(abl_dir, tables_dir, report_dir, n_boot=n_boot, seed=seed)
        print(f"[ok] wrote {len(written)} table files to {tables_dir}")
        for p in written:
            print(f"  {p}")
        return

    from annotool.sam.predictor import SamSession

    model = args.model or cfg["model"]["name"]
    short = model_short_name(model)
    subset = CocoSubset(cfg)
    image_ids = subset.image_ids(args.split)
    if args.limit_images:
        image_ids = image_ids[: args.limit_images]

    done_key = f"done_{args.ablation}_{short}.txt" if args.ablation == "a3" else f"done_{args.ablation}.txt"
    done_path = abl_dir / done_key
    done = _load_done(done_path)
    todo = [i for i in image_ids if i not in done]
    print(f"[ablation={args.ablation}] model={model} split={args.split}: {len(image_ids)} total, {len(done & set(image_ids))} done, {len(todo)} to go")

    session = None
    if todo:
        session = SamSession(cfg, model)
        print(f"Loaded {model} in {session.load_seconds:.2f}s (warmup on first image)")
        session.set_image(subset.load_image(todo[0]))  # warm-up, untimed

    if args.ablation == "tiny_all":
        p1 = abl_dir / "a1_prompts.csv"
        p2 = abl_dir / "a2_multimask.csv"
        p3 = abl_dir / f"a3_{short}.csv"
        p4 = abl_dir / "a4_morphology.csv"
        for img_id in tqdm(todo, desc=f"tiny_all ({args.split})"):
            r1, r2, r3, r4, _ = eval_tiny_all_image(subset, session, img_id, model, dilation_ratio, kernel_size)
            _append_csv(p1, r1)
            _append_csv(p2, r2)
            _append_csv(p3, r3)
            _append_csv(p4, r4)
            _mark_done(done_path, img_id)
        if p3.exists():
            meta = _write_a3_meta(abl_dir / f"a3_{short}_meta.json", model, args.split, p3,
                                  session.load_seconds if session else 0.0)
            print(f"[ok] {short} meta: embed={meta['embed_mean_s']*1000:.1f}ms, dec={meta['decoder_mean_ms']:.1f}ms, rss={meta['peak_rss_mb']:.1f}MB")

    elif args.ablation == "a1":
        p1 = abl_dir / "a1_prompts.csv"
        for img_id in tqdm(todo, desc=f"a1 ({args.split})"):
            img = subset.load_image(img_id)
            session.set_image(img)
            rows = []
            for ann_id in subset.ann_ids(img_id):
                ann = subset.ann(ann_id)
                base = {"image_id": int(img_id), "ann_id": int(ann_id),
                        "category": subset.category_name(ann["category_id"]), "area": float(ann["area"])}
                rows.extend(eval_a1_instance(session, subset.gt_mask(ann_id), bbox_xyxy(ann), base, dilation_ratio))
            _append_csv(p1, rows)
            _mark_done(done_path, img_id)

    elif args.ablation == "a2":
        p2 = abl_dir / "a2_multimask.csv"
        for img_id in tqdm(todo, desc=f"a2 ({args.split})"):
            img = subset.load_image(img_id)
            session.set_image(img)
            rows = []
            for ann_id in subset.ann_ids(img_id):
                ann = subset.ann(ann_id)
                base = {"image_id": int(img_id), "ann_id": int(ann_id),
                        "category": subset.category_name(ann["category_id"]), "area": float(ann["area"])}
                rows.extend(eval_a2_instance(session, subset.gt_mask(ann_id), base, dilation_ratio))
            _append_csv(p2, rows)
            _mark_done(done_path, img_id)

    elif args.ablation == "a3":
        p3 = abl_dir / f"a3_{short}.csv"
        for img_id in tqdm(todo, desc=f"a3 {short} ({args.split})"):
            img = subset.load_image(img_id)
            embed_s = float(session.set_image(img))
            rows = []
            for ann_id in subset.ann_ids(img_id):
                ann = subset.ann(ann_id)
                base = {"image_id": int(img_id), "ann_id": int(ann_id),
                        "category": subset.category_name(ann["category_id"]), "area": float(ann["area"])}
                rows.extend(
                    eval_a3_instance(session, subset.gt_mask(ann_id), bbox_xyxy(ann), base, model, embed_s, dilation_ratio)
                )
            _append_csv(p3, rows)
            _mark_done(done_path, img_id)
        if p3.exists():
            meta = _write_a3_meta(abl_dir / f"a3_{short}_meta.json", model, args.split, p3,
                                  session.load_seconds if session else 0.0)
            print(f"[ok] {short} meta: embed={meta['embed_mean_s']*1000:.1f}ms, dec={meta['decoder_mean_ms']:.1f}ms, rss={meta['peak_rss_mb']:.1f}MB")

    elif args.ablation == "a4":
        p4 = abl_dir / "a4_morphology.csv"
        for img_id in tqdm(todo, desc=f"a4 ({args.split})"):
            img = subset.load_image(img_id)
            session.set_image(img)
            rows = []
            for ann_id in subset.ann_ids(img_id):
                ann = subset.ann(ann_id)
                gt = subset.gt_mask(ann_id)
                box = bbox_xyxy(ann)
                base = {"image_id": int(img_id), "ann_id": int(ann_id),
                        "category": subset.category_name(ann["category_id"]), "area": float(ann["area"])}
                p_box = session.predict(box=box, multimask=False)
                click_run = run_clicks(session, gt, max_clicks=3, feed_logits=True, keep_masks_at=(3,))
                rows.extend(
                    eval_a4_instance(gt, {"box": p_box.masks[0], "click_3": click_run.masks_at[3]},
                                     base, kernel_size=kernel_size, dilation_ratio=dilation_ratio)
                )
            _append_csv(p4, rows)
            _mark_done(done_path, img_id)

    print(f"[ok] ablation={args.ablation} finished in {abl_dir}")


if __name__ == "__main__":
    main()
