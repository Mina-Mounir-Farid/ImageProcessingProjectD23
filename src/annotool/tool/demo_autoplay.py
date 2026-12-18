"""Self-playing tutorial for the annotation tool (teaching aid, logs nothing).

It opens the same OpenCV window as the real tool and *plays the steps by itself* on one
practice object, with a caption explaining each step, so new annotators can see how clicks,
boxes and polygon vertices produce a mask before they try it by hand.

This writes NO session logs and produces NO results -- it only demonstrates the controls.
The real, timed sessions are still done by hand (README section 5).

Controls during playback:
    SPACE / n / Right  = next step        b / Left = previous step
    a                  = toggle autoplay   q / Esc  = quit

Usage:
    python -m annotool.tool.demo_autoplay                 # default practice object, both modes
    python -m annotool.tool.demo_autoplay --mode sam      # only the SAM chapter
    python -m annotool.tool.demo_autoplay --mode polygon  # only the polygon chapter
    python -m annotool.tool.demo_autoplay --set practice --index 2
    python -m annotool.tool.demo_autoplay --selftest      # build frames, no window (for CI)
"""
from __future__ import annotations

import argparse
import json
import sys

import cv2
import numpy as np

from annotool.config import load_config, path_of
from annotool.data.coco_io import CocoSubset, bbox_xyxy
from annotool.eval.metrics import iou
from annotool.eval.simulate_clicks import next_click
from annotool.sam.predictor import SamSession
from annotool.viz import (add_caption, draw_box, draw_points, draw_polygon,
                          draw_target, overlay_mask)

WINDOW = "annotool - self-playing tutorial"
HELP = "SPACE/n:next  b:prev  a:autoplay  q:quit"
AUTOPLAY_MS = 1400

# A clear, reasonably large default practice object (teddy bear) if nothing is specified.
DEFAULT_IMAGE_ID = 220310
DEFAULT_ANN_ID = 1161337


class Frame:
    def __init__(self, rgb: np.ndarray, caption: str):
        self.rgb = rgb
        self.caption = caption


def _pick_object(cfg, subset: CocoSubset, args) -> tuple[int, int, list[float], str]:
    """Return (image_id, ann_id, target_xy, category) from the timing tasks or CLI overrides."""
    if args.image_id is not None and args.ann_id is not None:
        ann = subset.ann(args.ann_id)
        cat = subset.category_name(ann["category_id"])
        x0, y0, x1, y1 = bbox_xyxy(ann)
        return args.image_id, args.ann_id, [float((x0 + x1) / 2), float((y0 + y1) / 2)], cat

    tasks_path = path_of(cfg, "subset_dir") / "timing_tasks.json"
    if tasks_path.exists():
        with open(tasks_path, "r", encoding="utf-8") as f:
            tasks = json.load(f)
        items = tasks["sets"].get(args.set, [])
        if items:
            it = items[args.index % len(items)]
            return it["image_id"], it["ann_id"], it["target_xy"], it["category"]
    # fall back to the hard-coded default
    ann = subset.ann(DEFAULT_ANN_ID)
    cat = subset.category_name(ann["category_id"])
    return DEFAULT_IMAGE_ID, DEFAULT_ANN_ID, list(ann.get("target_xy", [0, 0])), cat


def build_sam_frames(img, gt, session, cat, target_xy, max_steps=4) -> list[Frame]:
    frames: list[Frame] = []
    base = draw_target(img.copy(), target_xy)
    frames.append(Frame(base, f"SAM mode - target: {cat} (magenta). Goal: cover the whole object."))

    # Click sequence mirrors the real clicker (simulate_clicks): deepest interior first,
    # then correct the largest error region (positive on a miss, negative on an overflow).
    points: list[tuple[int, int]] = []
    labels: list[int] = []
    pred = np.zeros_like(gt)
    best_pred, best_pts, best_labs, best_iou = pred, [], [], 0.0
    prev_logits = None
    for k in range(1, max_steps + 1):
        click = next_click(pred, gt)
        if click is None:
            break
        x, y, label = click
        points.append((x, y))
        labels.append(label)
        if k == 1:
            p = session.predict(points=points, labels=labels, multimask=True)
            best = p.best
        else:
            p = session.predict(points=points, labels=labels, mask_input=prev_logits, multimask=False)
            best = 0
        pred = p.masks[best]
        prev_logits = p.logits[best]
        cur_iou = iou(pred, gt)
        # Stop a teaching demo as soon as an extra click stops helping: show best masks only.
        if k > 1 and cur_iou < best_iou:
            points.pop(); labels.pop()
            break
        best_pred, best_pts, best_labs, best_iou = pred, list(points), list(labels), cur_iou
        vis = overlay_mask(img.copy(), pred)
        draw_points(vis, points, labels)
        vis = draw_target(vis, target_xy)
        if k == 1:
            cap = f"Step {k}: left-click on the object -> SAM proposes a mask (IoU {cur_iou:.2f}). 'm' cycles 3 options."
        elif label == 0:
            cap = f"Step {k}: RIGHT-click on a wrong area (red) -> SAM removes it (IoU {cur_iou:.2f})."
        else:
            cap = f"Step {k}: LEFT-click on a missed area (green) -> SAM adds it (IoU {cur_iou:.2f})."
        frames.append(Frame(vis, cap))
        if cur_iou >= 0.9:
            break

    final = overlay_mask(img.copy(), best_pred)
    draw_points(final, best_pts, best_labs)
    frames.append(Frame(final, f"Press Enter/a to ACCEPT the blue mask. Final IoU vs ground truth = {best_iou:.2f}."))

    # Box alternative.
    ys, xs = np.where(gt)
    box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
    pb = session.predict(box=box, multimask=False)
    vb = overlay_mask(img.copy(), pb.masks[0])
    draw_box(vb, box)
    frames.append(Frame(vb, f"Alternative: DRAG a box around the object -> one mask, no clicks (IoU {iou(pb.masks[0], gt):.2f})."))
    return frames


def _sam_best(session, gt, max_steps=4):
    """Run the simulated clicker and return (mask, points, labels, iou) at the best step."""
    points: list[tuple[int, int]] = []
    labels: list[int] = []
    pred = np.zeros_like(gt)
    best_pred, best_pts, best_labs, best_iou = pred, [], [], 0.0
    prev_logits = None
    for k in range(1, max_steps + 1):
        click = next_click(pred, gt)
        if click is None:
            break
        x, y, label = click
        points.append((x, y)); labels.append(label)
        if k == 1:
            p = session.predict(points=points, labels=labels, multimask=True); best = p.best
        else:
            p = session.predict(points=points, labels=labels, mask_input=prev_logits, multimask=False); best = 0
        pred = p.masks[best]; prev_logits = p.logits[best]
        cur = iou(pred, gt)
        if k > 1 and cur < best_iou:
            points.pop(); labels.pop(); break
        best_pred, best_pts, best_labs, best_iou = pred, list(points), list(labels), cur
        if cur >= 0.9:
            break
    return best_pred, best_pts, best_labs, best_iou


def _poly_from_gt(gt):
    """Return (vertices, filled_mask, iou) of a simplified polygon traced from the GT outline."""
    contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [], np.zeros_like(gt), 0.0
    cnt = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True).reshape(-1, 2).astype(float)
    if len(approx) > 18:
        approx = approx[np.linspace(0, len(approx) - 1, 18).round().astype(int)]
    poly_mask = np.zeros(gt.shape, np.uint8)
    cv2.fillPoly(poly_mask, [np.round(approx).astype(np.int32)], 1)
    return [tuple(v) for v in approx], poly_mask.astype(bool), iou(poly_mask.astype(bool), gt)


def build_object_preview(img, gt, session, cat, target_xy, idx, total) -> list[Frame]:
    """Compact per-object preview for a whole-set walkthrough: target -> suggested SAM -> suggested polygon."""
    frames = [Frame(draw_target(img.copy(), target_xy),
                    f"Object {idx + 1}/{total}: {cat}. The magenta crosshair marks what to annotate.")]
    if session is not None:
        pred, pts, labs, io = _sam_best(session, gt)
        vis = overlay_mask(img.copy(), pred); draw_points(vis, pts, labs); vis = draw_target(vis, target_xy)
        frames.append(Frame(vis, f"SAM way: ~{len(pts)} click(s) give this mask (IoU {io:.2f}). Then press Enter."))
    verts, pmask, pio = _poly_from_gt(gt)
    vis = draw_polygon(img.copy(), verts, closed=True)
    vis = overlay_mask(vis, pmask)
    frames.append(Frame(vis, f"Polygon way: trace ~{len(verts)} corners along the outline (IoU {pio:.2f}). Then press Enter."))
    return frames


def build_polygon_frames(img, gt, cat, target_xy) -> list[Frame]:
    frames: list[Frame] = []
    base = draw_target(img.copy(), target_xy)
    frames.append(Frame(base, f"Polygon mode - same {cat}. You trace the outline by hand, corner by corner."))

    contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return frames
    cnt = max(contours, key=cv2.contourArea)
    eps = 0.01 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2).astype(float)
    if len(approx) > 18:  # keep the demo readable
        approx = approx[np.linspace(0, len(approx) - 1, 18).round().astype(int)]
    verts = [tuple(v) for v in approx]

    # Animate the vertices appearing at a few checkpoints.
    checkpoints = sorted({1, 2, max(1, len(verts) // 2), len(verts)})
    for n in checkpoints:
        vis = draw_target(img.copy(), target_xy)
        vis = draw_polygon(vis, verts[:n], closed=False)
        frames.append(Frame(vis, f"Left-click each corner along the outline ({n}/{len(verts)}).  'u' undoes the last vertex."))

    closed = draw_polygon(img.copy(), verts, closed=True)
    poly_mask = np.zeros(gt.shape, np.uint8)
    cv2.fillPoly(poly_mask, [np.round(approx).astype(np.int32)], 1)
    vis = overlay_mask(closed, poly_mask.astype(bool))
    frames.append(Frame(vis, f"Press Enter to CLOSE the polygon and accept it. IoU vs ground truth = {iou(poly_mask.astype(bool), gt):.2f}."))
    return frames


def _fit(rgb: np.ndarray, wmax: int, hmax: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(wmax / w, hmax / h, 1.0)
    if s < 1.0:
        rgb = cv2.resize(rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return rgb


def play(frames: list[Frame], wmax: int, hmax: int) -> None:
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    i, autoplay = 0, False
    while True:
        f = frames[i]
        disp = _fit(f.rgb, wmax, hmax)
        disp = cv2.cvtColor(disp, cv2.COLOR_RGB2BGR)
        disp = add_caption(disp, f"[{i + 1}/{len(frames)}] {f.caption}")
        disp = np.vstack([disp, np.full((26, disp.shape[1], 3), 40, np.uint8)])
        cv2.putText(disp, HELP, (6, disp.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, disp)
        key = cv2.waitKey(AUTOPLAY_MS if autoplay else 0) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("a"):
            autoplay = not autoplay
        elif key in (ord("b"), 81):   # 81 = left arrow (some builds)
            i = max(0, i - 1)
        elif key in (ord("n"), 32, 83, 255) or autoplay:  # space / right / timeout
            if i + 1 >= len(frames):
                if autoplay:
                    autoplay = False
                else:
                    break
            else:
                i += 1
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", default="both", choices=["both", "sam", "polygon"])
    ap.add_argument("--set", default="practice")
    ap.add_argument("--index", type=int, default=2)  # the teddy bear in the practice set
    ap.add_argument("--image-id", type=int, default=None)
    ap.add_argument("--ann-id", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--all", action="store_true", help="walk through every object in --set (suggested solution each)")
    ap.add_argument("--selftest", action="store_true", help="build frames without opening a window")
    args = ap.parse_args()

    cfg = load_config(args.config)
    subset = CocoSubset(cfg)

    frames: list[Frame] = []
    if args.all:
        # Guided preview of a whole set: one suggested SAM + polygon per object.
        tasks_path = path_of(cfg, "subset_dir") / "timing_tasks.json"
        with open(tasks_path, "r", encoding="utf-8") as f:
            items = json.load(f)["sets"][args.set]
        session = None
        if args.mode in ("both", "sam"):
            print("Loading SAM 2 ...")
            session = SamSession(cfg, args.model)
        for i, it in enumerate(items):
            img = subset.load_image(it["image_id"])
            gt = subset.gt_mask(it["ann_id"])
            if session is not None:
                session.set_image(img)
            frames += build_object_preview(img, gt, session, it["category"], it["target_xy"], i, len(items))
            print(f"  built preview {i + 1}/{len(items)} ({it['category']})")
    else:
        image_id, ann_id, target_xy, cat = _pick_object(cfg, subset, args)
        img = subset.load_image(image_id)
        gt = subset.gt_mask(ann_id)
        if args.mode in ("both", "sam"):
            print("Loading SAM 2 ...")
            session = SamSession(cfg, args.model)
            session.set_image(img)
            frames += build_sam_frames(img, gt, session, cat, target_xy)
        if args.mode in ("both", "polygon"):
            frames += build_polygon_frames(img, gt, cat, target_xy)

    if not frames:
        sys.exit("no frames built (missing data?)")
    print(f"{len(frames)} tutorial frames ({'walkthrough of set ' + args.set if args.all else 'single object'}).")
    if args.selftest:
        for n, f in enumerate(frames, 1):
            print(f"  {n:2d}. {f.caption}")
        return

    tool = cfg.get("tool", {})
    wmax, hmax = tool.get("window_max", [1600, 900])
    play(frames, int(wmax), int(hmax))


if __name__ == "__main__":
    main()
