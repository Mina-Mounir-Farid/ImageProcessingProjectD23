"""Build the timed-annotation task file (counterbalanced manual-vs-tool timing).

* timed objects: n_timed test images drawn with `seed`, one eligible instance each, alternately
  assigned to sets S1 / S2 (equal size);
* practice objects: n_practice dev images, one instance each (excluded from analysis);
* schedule: per annotator, practice in both modes, then the two sets in counterbalanced
  (set x mode x order) conditions, so nobody labels the same object in both modes.

Usage:  python -m annotool.data.make_timing_tasks                     # M2 pilot (seed 42)
        python -m annotool.data.make_timing_tasks --seed 43 --names S3 S4 \
            --exclude data/subset/timing_tasks.json --out data/subset/study_tasks.json   # M3 study
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from annotool.config import ROOT, load_config
from annotool.data.coco_io import CocoSubset
from annotool.eval.metrics import first_click_point

MANUAL, TOOL = "polygon", "sam"


def select_timing_tasks(
    splits: dict[str, list[int]],
    instances: dict[int, list[int]],
    n_timed: int,
    n_practice: int,
    seed: int,
    names: tuple[str, str] = ("S1", "S2"),
    exclude_images: set[int] | None = None,
) -> dict[str, list[tuple[int, int]]]:
    """Pure selection: returns {'practice': [(image_id, ann_id)], names[0]: [...], names[1]: [...]}."""
    if n_timed % 2:
        raise ValueError("n_timed must be even (two equal sets)")
    exclude_images = exclude_images or set()
    rng = np.random.default_rng(seed)

    def draw(pool: list[int], n: int) -> list[tuple[int, int]]:
        pool = sorted(i for i in pool if i not in exclude_images)
        if len(pool) < n:
            raise ValueError(f"only {len(pool)} images available, need {n}")
        chosen = [pool[i] for i in rng.permutation(len(pool))[:n]]
        return [(img, int(rng.choice(sorted(instances[img])))) for img in chosen]

    practice = draw(splits["dev"], n_practice)
    timed = draw(splits["test"], n_timed)
    return {"practice": practice, names[0]: timed[0::2], names[1]: timed[1::2]}


def counterbalanced_schedule(annotators: list[str], names: tuple[str, str]) -> dict[str, list[list[str]]]:
    a, b = names
    conditions = [
        [[a, MANUAL], [b, TOOL]],
        [[a, TOOL], [b, MANUAL]],
        [[b, MANUAL], [a, TOOL]],
        [[b, TOOL], [a, MANUAL]],
    ]
    practice = [["practice", MANUAL], ["practice", TOOL]]
    return {ann: practice + conditions[i % len(conditions)] for i, ann in enumerate(annotators)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-timed", type=int, default=None)
    ap.add_argument("--n-practice", type=int, default=None)
    ap.add_argument("--names", nargs=2, default=["S1", "S2"])
    ap.add_argument("--annotators", nargs="+", default=None)
    ap.add_argument("--exclude", nargs="*", default=[], help="task files whose timed images must be excluded")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    t = cfg["timing"]
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    subset = CocoSubset(cfg)

    excluded: set[int] = set()
    for p in args.exclude:
        with open(ROOT / p if not Path(p).is_absolute() else p, "r", encoding="utf-8") as f:
            doc = json.load(f)
        excluded |= {int(x["image_id"]) for name, items in doc["sets"].items() if name != "practice" for x in items}

    picked = select_timing_tasks(subset.splits, subset.instances,
                                 n_timed=args.n_timed or int(t["n_timed"]),
                                 n_practice=args.n_practice or int(t["n_practice"]),
                                 seed=seed, names=tuple(args.names), exclude_images=excluded)

    sets = {}
    for name, pairs in picked.items():
        items = []
        for image_id, ann_id in pairs:
            ann = subset.ann(ann_id)
            items.append({"image_id": image_id, "ann_id": ann_id, "category_id": ann["category_id"],
                          "category": subset.category_name(ann["category_id"]),
                          "area": float(ann["area"]),
                          "target_xy": list(first_click_point(subset.gt_mask(ann_id)))})
        sets[name] = items

    annotators = args.annotators or list(t.get("annotators", ["A1", "A2", "A3"]))
    doc = {"seed": seed, "names": args.names, "excluded_images": sorted(excluded), "sets": sets,
           "schedule": counterbalanced_schedule(annotators, tuple(args.names)),
           "modes": {"polygon": "manual polygon (baseline)", "sam": "SAM 2 tool"}}
    out = Path(args.out) if args.out else Path(t["tasks_file"])
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)

    print(f"[ok] {out}: " + ", ".join(f"{k}={len(v)}" for k, v in sets.items()))
    print("Schedule (run in this order):")
    for ann, steps in doc["schedule"].items():
        print(f"  {ann}: " + " -> ".join(f"{s}/{m}" for s, m in steps))


if __name__ == "__main__":
    main()
