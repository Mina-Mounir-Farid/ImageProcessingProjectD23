# Evaluation Protocol (fixed at Milestone 1)

Project 23 — Team D23-G1. This protocol is implemented unchanged in Phases 2–3; any change must be
reported as a deviation in the M2/M3 report.

## 1. Data
- COCO val2017 subset built by `python -m annotool.data.make_subset` (seed 42): `iscrowd = 0`,
  mask area ≥ 1,024 px, 400 images, ≤ 3 instances per image, **50 dev / 350 test** images.
- **dev**: protocol tuning, practice rounds, demos. **test**: every reported number.
- Ground truth: `pycocotools` `annToMask` of the COCO polygon/RLE annotation, full resolution.
- Size buckets (COCO convention): medium 32² ≤ area < 96², large ≥ 96².

## 2. Mask-quality metrics
| Metric | Definition |
|---|---|
| IoU | $\lvert P\cap G\rvert / \lvert P\cup G\rvert$ on full-resolution binary masks (`eval/metrics.py::iou`) |
| mIoU | mean IoU over **instances** (also per category and per size bucket) |
| mIoU@k | mIoU after k simulated clicks, k ∈ {1, 3, 5}; curve for k = 1…20 |
| NoC@τ | smallest k with IoU ≥ τ, τ ∈ {0.85, 0.90}; if never reached within 20 clicks, count 20 |
| NoF@τ | number of instances that never reach τ within 20 clicks |
| Boundary IoU (Phase 3) | IoU of the inner boundary bands of width d = 2 % of the image diagonal |
| CI | 95 % bootstrap over images (1,000 resamples, seed 42) |

## 3. Prompt protocols (automatic, no human)
- **Box prompt**: GT bbox converted to `[x0, y0, x1, y1]`, `multimask_output=False`.
- **Click 1**: deepest interior point of GT (maximum of the Euclidean distance transform of the
  zero-padded mask, `metrics.first_click_point`), positive label, `multimask_output=True`, keep the
  candidate with the highest predicted IoU.
- **Click k > 1** (Phase 2): FN = G \ P, FP = P \ G; compute the padded distance transform of
  each; click at the argmax of the larger one (positive if FN, negative if FP). All previous clicks
  plus the previous best low-res logits (`mask_input`) are passed; `multimask_output=False`.
- **GrabCut** (Phase 2): `cv2.grabCut` with `GC_INIT_WITH_RECT`, 5 iterations, rectangle = GT box
  expanded by 5 px and clipped to the image (GrabCut fixes everything outside the rectangle as
  background), `cv2.setRNGSeed(42)`; foreground = `GC_FGD | GC_PR_FGD`.

## 4. Human annotation timing
| Item | Rule |
|---|---|
| Tool | same OpenCV window for both modes (SAM prompts vs manual polygon) |
| Target indicator | crosshair at the GT deepest interior point + category name; GT mask never shown |
| Start | first frame showing the target (image embedding already computed) |
| Stop | accept key press |
| Logged separately | embedding time per image, decoder time per prompt |
| Reported | per mode: n, mean ± std, median time per object; interactions per object; IoU of accepted masks vs GT |
| Speed-up | median manual time ÷ median tool time (+ bootstrap CI) |
| Reference | COCO polygon annotation ≈ 79 s per instance (Lin et al., 2014) |

**Fairness:**
- Both modes use the same instances and the same machine, screen and mouse.
- 5 dev practice objects per mode are excluded from analysis.
- The timed objects are split into two sets. Annotators are counterbalanced: half do set 1 manual and set 2 with the tool, the other half the reverse.
- No annotator labels the same object twice.
- Statistics: paired Wilcoxon signed-rank test on per-instance mean times (`scipy.stats.wilcoxon`), reporting the p-value and the median difference.

## 5. Latency (CPU)
- The model is loaded once, and one warm-up `set_image` call is excluded from timing.
- Embedding time is measured per image; decoder time is measured per prompt call (`time.perf_counter`).
- Machine details are recorded with every run (`demo_summary.json` → `machine`).

## 6. Reproducibility
- Seed 42 everywhere (subset, sampling, bootstrap, GrabCut); seed 43 for the M3 user-study task set.
- Versions are pinned in `requirements.txt` and `requirements.lock.txt`. Configuration lives in `configs/default.yaml`.
- Raw per-instance CSVs and session logs are committed. Every table is regenerated from them by script.
