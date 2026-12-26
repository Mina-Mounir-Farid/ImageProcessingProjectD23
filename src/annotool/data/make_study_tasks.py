"""Build the Phase 3 user-study task file (disjoint from the Phase 2 pilot, size-balanced, counterbalanced).

* excludes EVERY image_id of the Phase 2 pilot file (practice + S1 + S2);
* practice: `n_practice_images` dev images whose eligible instances add up to `n_practice_objects`;
* S3 / S4: `n_images_per_set` test images each, all eligible instances of each image, images drawn
  with `seed` and split into the two sets by the partition that best balances the total number of
  objects and the medium / large counts;
* schedule: counterbalanced (set x mode x order) over `participants` (default P1..P4, the only
  perfectly balanced size), with the balance for 3, 4 and 5
  participants recorded explicitly.

The output uses the same schema as data/subset/timing_tasks.json, so the tool runs it directly:
  python -m annotool.tool.annotate --tasks data/subset/study_tasks.json --set S3 --mode sam --annotator P1 \
      --out outputs/study_sessions

Usage:  python -m annotool.data.make_study_tasks [--seed 43] [--out data/subset/study_tasks.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from annotool.config import ROOT, load_config
from annotool.data.coco_io import CocoSubset
from annotool.eval.metrics import first_click_point, size_bucket

MANUAL, TOOL = "polygon", "sam"
DEFAULT_OUT = "data/subset/study_tasks.json"
DEFAULT_EXCLUDE = "data/subset/timing_tasks.json"


def images_in_task_file(path: str | Path, include_practice: bool = True) -> set[int]:
    """All image_ids appearing in a tasks file (practice included by default)."""
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        doc = json.load(f)
    return {int(x["image_id"]) for name, items in doc["sets"].items()
            if include_practice or name != "practice" for x in items}


def image_profile(subset: CocoSubset, image_id: int) -> tuple[int, int, int]:
    """(n_objects, n_medium, n_large) of the eligible instances of one image."""
    areas = [float(subset.ann(a)["area"]) for a in subset.ann_ids(image_id)]
    return len(areas), sum(size_bucket(a) == "medium" for a in areas), sum(size_bucket(a) == "large" for a in areas)


def _balance_cost(a: np.ndarray, b: np.ndarray) -> int:
    """Weighted |difference| of (objects, medium, large); object count weighs double."""
    d = np.abs(np.asarray(a) - np.asarray(b))
    return int(2 * d[0] + d[1] + d[2])


def select_study_tasks(
    subset: CocoSubset,
    exclude_images: set[int],
    seed: int = 43,
    n_images_per_set: int = 9,
    n_practice_images: int = 3,
    n_practice_objects: int = 5,
    names: tuple[str, str] = ("S3", "S4"),
) -> tuple[dict[str, list[tuple[int, int]]], dict]:
    """Returns ({'practice': [(img, ann)], names[0]: [...], names[1]: [...]}, selection info)."""
    rng = np.random.default_rng(seed)

    # --- practice: dev images disjoint from the pilot, exactly n_practice_objects objects if possible
    dev = [i for i in sorted(subset.splits["dev"]) if i not in exclude_images]
    dev_order = [dev[j] for j in rng.permutation(len(dev))]
    practice_imgs = None
    for window in range(n_practice_images, len(dev_order) + 1):
        for comb in itertools.combinations(dev_order[:window], n_practice_images):
            if sum(len(subset.ann_ids(i)) for i in comb) == n_practice_objects:
                practice_imgs = list(comb)
                break
        if practice_imgs:
            break
    if practice_imgs is None:  # fall back to the first images, truncated to n_practice_objects objects
        practice_imgs = dev_order[:n_practice_images]
    practice = [(img, int(a)) for img in practice_imgs for a in sorted(subset.ann_ids(img))][:n_practice_objects]

    # --- timed sets: 2 * n_images_per_set test images, best balanced partition
    cand = [i for i in sorted(subset.splits["test"]) if i not in exclude_images]
    n_pool = 2 * n_images_per_set
    if len(cand) < n_pool:
        raise ValueError(f"only {len(cand)} test images available, need {n_pool}")
    pool = [cand[j] for j in rng.permutation(len(cand))[:n_pool]]
    prof = {i: np.array(image_profile(subset, i)) for i in pool}
    best = None
    for comb in itertools.combinations(range(1, n_pool), n_images_per_set - 1):
        idx_a = (0,) + comb
        idx_b = tuple(k for k in range(n_pool) if k not in idx_a)
        sa = np.sum([prof[pool[k]] for k in idx_a], axis=0)
        sb = np.sum([prof[pool[k]] for k in idx_b], axis=0)
        cost = _balance_cost(sa, sb)
        if best is None or cost < best[0]:
            best = (cost, idx_a, idx_b)
        if cost == 0:
            break
    cost, idx_a, idx_b = best
    sets_imgs = {names[0]: sorted(pool[k] for k in idx_a), names[1]: sorted(pool[k] for k in idx_b)}
    out = {"practice": practice}
    for name, imgs in sets_imgs.items():
        out[name] = [(img, int(a)) for img in imgs for a in sorted(subset.ann_ids(img))]
    info = {"candidate_test_images": len(cand), "pool_images": pool, "partition_cost": int(cost),
            "practice_images": practice_imgs}
    return out, info


def counterbalanced_schedule(participants: list[str], names: tuple[str, str]) -> dict[str, list[list[str]]]:
    """Same 4-condition cycle as the Phase 2 pilot: every participant uses both modes and both sets."""
    a, b = names
    conditions = [
        [[a, MANUAL], [b, TOOL]],
        [[a, TOOL], [b, MANUAL]],
        [[b, MANUAL], [a, TOOL]],
        [[b, TOOL], [a, MANUAL]],
    ]
    practice = [["practice", MANUAL], ["practice", TOOL]]
    return {p: [list(s) for s in practice + conditions[i % 4]] for i, p in enumerate(participants)}


def schedule_balance(schedule: dict[str, list[list[str]]], names: tuple[str, str]) -> dict[str, dict]:
    """For the first n = 3, 4, 5 participants: counts of (set, mode) and of the starting mode."""
    keys = list(schedule)
    out = {}
    for n in (3, 4, 5):
        if n > len(keys):
            continue
        sub = [schedule[k][2:] for k in keys[:n]]
        cell = {f"{s}/{m}": sum([s, m] in steps for steps in sub) for s in names for m in (MANUAL, TOOL)}
        out[f"n={n}"] = {
            "participants": keys[:n],
            "cells": cell,
            "start_manual": sum(steps[0][1] == MANUAL for steps in sub),
            "start_tool": sum(steps[0][1] == TOOL for steps in sub),
            "manual_first_set": {s: sum(steps[0][0] == s and steps[0][1] == MANUAL for steps in sub) for s in names},
            "perfectly_balanced": len(set(cell.values())) == 1,
        }
    return out


def set_summary(subset: CocoSubset, items: list[tuple[int, int]]) -> dict:
    areas = [float(subset.ann(a)["area"]) for _, a in items]
    return {"n_images": len({i for i, _ in items}), "n_objects": len(items),
            "n_medium": sum(size_bucket(a) == "medium" for a in areas),
            "n_large": sum(size_bucket(a) == "large" for a in areas)}


def build_study_doc(subset: CocoSubset, exclude_path: str = DEFAULT_EXCLUDE, seed: int = 43,
                    n_images_per_set: int = 9, participants: list[str] | None = None,
                    names: tuple[str, str] = ("S3", "S4")) -> dict:
    # four is the only perfectly counterbalanced size (see schedule_balance); the protocol allows 3-5
    participants = participants or ["P1", "P2", "P3", "P4"]
    excluded = images_in_task_file(exclude_path, include_practice=True)
    picked, info = select_study_tasks(subset, excluded, seed=seed, n_images_per_set=n_images_per_set, names=names)
    sets = {}
    for name, pairs in picked.items():
        items = []
        for image_id, ann_id in pairs:
            ann = subset.ann(ann_id)
            items.append({"image_id": image_id, "ann_id": ann_id, "category_id": ann["category_id"],
                          "category": subset.category_name(ann["category_id"]),
                          "area": float(ann["area"]), "size": size_bucket(float(ann["area"])),
                          "target_xy": list(first_click_point(subset.gt_mask(ann_id)))})
        sets[name] = items
    schedule = counterbalanced_schedule(participants, names)
    return {
        "seed": seed, "names": list(names), "phase": "M3 user study",
        "excluded_from": exclude_path, "excluded_images": sorted(excluded),
        "sets": sets,
        "set_summary": {k: set_summary(subset, v) for k, v in picked.items()},
        "selection": info,
        "schedule": schedule,
        "schedule_balance": schedule_balance(schedule, names),
        "modes": {"polygon": "manual polygon (baseline)", "sam": "SAM 2 tool"},
        "sessions_dir": "outputs/study_sessions",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--n-images-per-set", type=int, default=9)
    ap.add_argument("--exclude", default=DEFAULT_EXCLUDE)
    ap.add_argument("--participants", nargs="+", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if out.name == "timing_tasks.json":
        raise SystemExit("refusing to overwrite the Phase 2 timing_tasks.json")
    doc = build_study_doc(CocoSubset(load_config(args.config)), args.exclude, args.seed,
                          args.n_images_per_set, args.participants)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(f"[ok] {out}")
    for k, s in doc["set_summary"].items():
        print(f"  {k}: {s}")
    print("Schedule (run in this order):")
    for p, steps in doc["schedule"].items():
        print(f"  {p}: " + " -> ".join(f"{s}/{m}" for s, m in steps))
    print(json.dumps(doc["schedule_balance"], indent=1))


if __name__ == "__main__":
    main()
