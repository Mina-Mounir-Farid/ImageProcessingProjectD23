"""Generate UI screenshots for the report and the slides.

These are produced by driving the tool's own rendering pipeline (`tool.render.compose`) on real
subset images with real SAM 2 output, so they show exactly what an annotator sees and regenerate
byte-for-byte from the committed inputs. Nothing is mocked up or drawn by hand.

Panels
  m3_ui_sam_box        SAM 2 mode: a box prompt and the resulting mask
  m3_ui_sam_refined    the same object after a corrective negative click
  m3_ui_sam_candidates the three candidate masks of one ambiguous click (the `m` key -- ablation A2)
  m3_ui_polygon        manual polygon mode, mid-drawing
  m3_ui_help           the in-tool help overlay
  m3_ui_strip          a single figure combining the SAM, polygon and help panels for the report

Usage:  python scripts/make_screenshots.py [--image-id N] [--out report/figures]

Writes to outputs/figures/ and copies to report/figures/ (the slides read from there).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from annotool.config import ROOT, load_config, path_of          # noqa: E402
from annotool.data.coco_io import CocoSubset, bbox_xyxy         # noqa: E402
from annotool.eval.metrics import first_click_point             # noqa: E402
from annotool.eval.report_utils import copy_to_report           # noqa: E402
from annotool.tool.render import View, compose                  # noqa: E402
from annotool.tool.state import POLYGON, SAM, ObjectState       # noqa: E402

MAX_W, MAX_H = 1120, 720
LABEL_H = 46


def label(frame: np.ndarray, text: str) -> np.ndarray:
    """Caption strip above a panel, so the figure is readable without the surrounding prose.

    The panel is widened if the caption does not fit, rather than letting it run off the edge.
    cv2.putText is ASCII-only, so callers must keep captions ASCII (a middle dot renders as '??').
    """
    scale, thick = 0.68, 2
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    width = max(frame.shape[1], tw + 28)
    if width > frame.shape[1]:
        frame = pad_to(frame, width)
    bar = np.full((LABEL_H, width, 3), 245, np.uint8)
    cv2.putText(bar, text, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, scale, (24, 32, 48), thick, cv2.LINE_AA)
    cv2.line(bar, (0, LABEL_H - 1), (width, LABEL_H - 1), (205, 212, 222), 1)
    return np.vstack([bar, frame])


def pad_to(frame: np.ndarray, width: int) -> np.ndarray:
    if frame.shape[1] >= width:
        return frame
    pad = np.full((frame.shape[0], width - frame.shape[1], 3), 245, np.uint8)
    return np.hstack([frame, pad])


def pick_object(subset: CocoSubset, image_id: int | None) -> tuple[int, int]:
    """A large object on a landscape image; deterministic given the subset.

    Landscape is preferred because a portrait panel makes a tall, narrow figure that wastes the
    width of a report page and a slide.
    """
    if image_id is not None:
        return image_id, subset.ann_ids(image_id)[0]
    best = None
    for iid in subset.image_ids("dev"):
        for aid in subset.ann_ids(iid):
            ann = subset.ann(aid)
            h, w = subset.load_image(iid).shape[:2]
            if w <= h or ann["area"] < 20000:
                continue
            score = ann["area"] / (h * w)                 # fills a good share of the frame
            if 0.12 < score < 0.55 and (best is None or score > best[0]):
                best = (score, iid, aid)
        if best is not None and best[0] > 0.3:
            break
    if best is not None:
        return best[1], best[2]
    iid = subset.image_ids("dev")[0]
    return iid, subset.ann_ids(iid)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--image-id", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out) if args.out else path_of(cfg, "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = path_of(cfg, "report")

    subset = CocoSubset(cfg)
    image_id, ann_id = pick_object(subset, args.image_id)
    img = subset.load_image(image_id)
    ann = subset.ann(ann_id)
    gt = subset.gt_mask(ann_id)
    category = subset.category_name(ann["category_id"])
    target = first_click_point(gt)
    view = View.fit(img.shape[0], img.shape[1], MAX_W, MAX_H)
    print(f"image {image_id}, object {ann_id} ({category})")

    from annotool.sam.predictor import SamSession
    print("Loading SAM 2 ...")
    session = SamSession(cfg, None)
    session.set_image(img)

    def predict(**kw):
        return session.predict(**kw)

    written: list[Path] = []

    def save(name: str, frame: np.ndarray, caption: str) -> np.ndarray:
        panel = label(frame, caption)
        p = out_dir / f"{name}.png"
        cv2.imwrite(str(p), panel)
        written.append(p)
        print(f"  [ok] {p.name}  {panel.shape[1]}x{panel.shape[0]}")
        return panel

    # ---------------------------------------------------------------- 1. box prompt
    st = ObjectState(mode=SAM)
    box = bbox_xyxy(ann)
    st.set_box([int(v) for v in box], predict)
    iou_box = _iou(st.pred.masks[st.cand], gt)
    sam_box = save("m3_ui_sam_box",
                   compose(img, st, view, f"SAM 2  |  {category}  |  box prompt", target_xy=target),
                   f"SAM 2 mode: one box prompt  (IoU {iou_box:.3f})")

    # ---------------------------------------------------------------- 2. corrective click
    err = np.logical_and(st.pred.masks[st.cand], ~gt)       # a real false-positive region
    if err.sum() > 50:
        ys, xs = np.nonzero(err)
        k = int(np.argmax((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
        st.add_point((int(xs[k]), int(ys[k])), 0, predict)
        iou_ref = _iou(st.pred.masks[st.cand], gt)
        save("m3_ui_sam_refined",
             compose(img, st, view, f"SAM 2  |  {category}  |  box + 1 negative click", target_xy=target),
             f"After one corrective negative click:  IoU {iou_box:.3f} -> {iou_ref:.3f}")

    # ---------------------------------------------------------------- 3. the m key (ablation A2)
    # Search for an object whose three candidates genuinely disagree -- that is what the key is
    # for. Picking the first object available tends to give two near-empty masks, which illustrates
    # nothing. "Informative" = at least two usable candidates and a wide spread between best and
    # the model's own pick.
    print("Searching for a candidate-ambiguous object (this is what the m key is for) ...")
    demo = None
    for iid in subset.image_ids("dev")[:28]:
        dimg = subset.load_image(iid)
        if dimg.shape[1] <= dimg.shape[0]:
            continue
        session.set_image(dimg)
        for aid in subset.ann_ids(iid):
            dgt = subset.gt_mask(aid)
            if dgt.sum() < 15000:
                continue
            pred = session.predict(points=[first_click_point(dgt)], labels=[1], multimask=True)
            ious = [_iou(m, dgt) for m in pred.masks]
            spread = max(ious) - ious[int(pred.best)]
            usable = sum(1 for v in ious if v > 0.25)
            if usable >= 2 and spread > 0.15 and (demo is None or spread > demo[0]):
                demo = (spread, iid, aid, ious)
        if demo is not None and demo[0] > 0.45:
            break

    if demo is None:
        demo = (0.0, image_id, ann_id, None)
        print("  (no clearly ambiguous object found; using the main one)")
    _, c_iid, c_aid, _ = demo
    c_img, c_gt = subset.load_image(c_iid), subset.gt_mask(c_aid)
    c_cat = subset.category_name(subset.ann(c_aid)["category_id"])
    c_target = first_click_point(c_gt)
    c_view = View.fit(c_img.shape[0], c_img.shape[1], MAX_W, MAX_H)
    session.set_image(c_img)

    st_c = ObjectState(mode=SAM)
    st_c.add_point(c_target, 1, predict)
    best_i = int(st_c.pred.best)
    ious = [_iou(m, c_gt) for m in st_c.pred.masks]
    oracle_i = int(np.argmax(ious))
    print(f"  object {c_aid} ({c_cat}): candidate IoUs {[f'{v:.3f}' for v in ious]}, "
          f"model picks {best_i + 1}, oracle {oracle_i + 1}")

    panels = []
    n_cand = len(st_c.pred.masks)
    for i in range(n_cand):
        st_c.cand = i
        frame = compose(c_img, st_c, c_view, f"candidate {i + 1}/{n_cand} - press m to cycle",
                        target_xy=c_target)
        tag = "model's pick" if i == best_i else ("best available" if i == oracle_i else "")
        cap = f"m x{i}:  IoU {ious[i]:.3f}" + (f"  <- {tag}" if tag else "")
        panels.append(label(cv2.resize(frame, None, fx=0.56, fy=0.56, interpolation=cv2.INTER_AREA),
                            cap))
    h = min(p.shape[0] for p in panels)
    cands = np.hstack([p[:h] for p in panels])
    p = out_dir / "m3_ui_sam_candidates.png"
    cv2.imwrite(str(p), cands)
    written.append(p)
    print(f"  [ok] {p.name}  {cands.shape[1]}x{cands.shape[0]}")
    session.set_image(img)                     # restore for the panels that follow

    # ---------------------------------------------------------------- 4. polygon mode
    st_p = ObjectState(mode=POLYGON)
    cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(cnts, key=cv2.contourArea).squeeze(1)
    approx = cv2.approxPolyDP(outline.reshape(-1, 1, 2), 0.006 * cv2.arcLength(outline, True), True)
    verts = [tuple(int(v) for v in pt[0]) for pt in approx]
    for v in verts[:max(3, int(len(verts) * 0.6))]:          # mid-drawing, deliberately unfinished
        st_p.add_vertex(v)
    poly = save("m3_ui_polygon",
                compose(img, st_p, view, f"Polygon  |  {category}  |  {len(st_p.vertices)} vertices so far",
                        target_xy=target),
                f"Manual polygon mode, mid-drawing  ({len(st_p.vertices)} of ~{len(verts)} vertices)")

    # ---------------------------------------------------------------- 5. help overlay
    helpf = save("m3_ui_help",
                 compose(img, st, view, "Help overlay (h / ?)", target_xy=target, show_help=True),
                 "In-tool help overlay (h / ?)")

    # ---------------------------------------------------------------- 6. report strip
    width = max(sam_box.shape[1], poly.shape[1], helpf.shape[1])
    strip = np.vstack([pad_to(f, width) for f in (sam_box, poly, helpf)])
    p = out_dir / "m3_ui_strip.png"
    cv2.imwrite(str(p), strip)
    written.append(p)
    print(f"  [ok] {p.name}  {strip.shape[1]}x{strip.shape[0]}")

    copy_to_report(written, report)
    print(f"[ok] {len(written)} screenshots -> {out_dir} (copies in {report / 'figures'})")


def _iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / union) if union else 1.0


if __name__ == "__main__":
    main()
