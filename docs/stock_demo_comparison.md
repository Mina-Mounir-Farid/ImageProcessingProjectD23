# Comparison against the stock SAM 2 demo

Project 23 · Team D23-G1 · Milestone 3

The M1 proposal listed "the stock SAM 2 demo, kept as a qualitative reference" as a third baseline
alongside GrabCut and manual polygons. This document records **what was actually measured, what was
not measurable, and why** — it contains no proposed or estimated timings.

---

## 1. Summary

| Comparison | Status | Where the numbers are |
|---|---|---|
| **Stock inference settings** of the same checkpoint, full test split | ✅ **Measured** — reproduces the benchmark exactly | §3, `outputs/stock_demo/` |
| **Interaction design** (stock single-click/box vs. our tool's prompting) | ✅ **Measured** as ablations | §4, `outputs/tables/m3_ablation_a1.csv`, `a2` |
| **Meta's hosted SAM 2 web demo** (segment-anything-2 demo site) | ❌ **Not measured — not measurable here** | §5 explains why |
| Qualitative side-by-side of the web demo UI | ⚠️ Observed informally, **no numbers claimed** | §5.2 |

The short version: we re-ran **stock inference settings of the same frozen checkpoint on the same
828 objects**, and it reproduces the main benchmark exactly — confirming the harness is sound and
that the value our pipeline adds is in *prompting and plumbing*, which §4 measures per-axis. We
deliberately publish **no number** against Meta's hosted web demo, because any such number would
confound checkpoint size, hardware, post-processing and interface, and we could not control any of
those.

---

## 2. What "stock" means here

"Stock SAM 2" in this project means the model used the way the official
`SAM2ImagePredictor` example uses it, with none of our additions:

| Axis | Stock setting | Our pipeline |
|---|---|---|
| Prompt | one positive click, or one box | box-then-click, multi-click refinement |
| Candidate masks | `multimask_output=True`, keep the highest predicted-IoU mask | same by default, plus the `m` key for the human to override |
| Iterative refinement | none — each prompt is independent | previous mask logits fed back as `mask_input` (`tool.feed_previous_logits: true`) |
| Embedding reuse | recomputed per call in naive usage | cached per image, next image prefetched in a background thread |
| Post-processing | none | none by default (ablation A4 found morphology harmful) |
| Checkpoint | `sam2.1_hiera_tiny.pt` | same — identical weights, never modified |

Only the **prompting and the plumbing** differ. That is deliberate: it makes the comparison
attributable.

---

## 3. Measured: stock settings on the full test split

`annotool.sam.demo_inference` is the original M1 reference script and implements exactly the stock
path: deepest-interior-point click with `multimask=True` keeping the best-scoring mask, and the
ground-truth box with `multimask=False`, with no logit feedback between prompts.

It was re-run for M3 on the **same 350 test images / 828 instances** as the main benchmark:

```powershell
.\run.ps1 python -m annotool.sam.demo_inference --split test --n-images 350 --no-overlays --out outputs/stock_demo
```

Outputs: `outputs/stock_demo/demo_results.csv` and `demo_summary.json` (per-instance IoU for both
prompt types, plus embedding and decoder timings measured on this machine).

### 3.1 Result: the stock path reproduces the benchmark exactly

| Quantity | Stock run (`outputs/stock_demo/`) | M3 benchmark (`outputs/tables/m3_main.csv`) | Difference |
|---|---|---|---|
| mIoU, 1 click | **0.6004** | 0.600 | — |
| mIoU, box | **0.8281** | 0.828 | — |
| mIoU, 1 click, medium | 0.6416 | 0.642 | — |
| mIoU, 1 click, large | 0.5591 | 0.559 | — |
| mIoU, box, medium | 0.8125 | 0.813 | — |
| mIoU, box, large | 0.8438 | 0.844 | — |

350 images, 828 instances, `sam2.1_hiera_tiny.pt`, seed 42 — identical on both sides.

This is the useful outcome of the re-run, and it is a *validation* result rather than a comparison:
the stock single-click and single-box paths agree with the corresponding rows of the main benchmark
to the printed precision. Two things follow.

1. **Our evaluation harness adds no accidental advantage.** The benchmark's `SAM 2 (1 click)` and
   `SAM 2 (box)` rows are reproduced by a completely separate script (`sam/demo_inference.py`,
   written at M1) that shares only the predictor wrapper. Had the harness been quietly giving the
   model extra information — leaking ground truth into prompt placement, mis-scoring, or applying
   post-processing — the two would diverge. They do not.
2. **Therefore "ours vs. stock" is not a quality gap at equal prompting.** With the *same* prompt,
   stock SAM 2 and our pipeline produce the same masks, because they are the same model called the
   same way. Everything our pipeline adds is in §4: *which prompts are available to the user* and
   *how quickly they can be issued*. We say so explicitly rather than presenting the A1 gains as if
   they were a model improvement.

### 3.2 Latency on a second machine

The main benchmark's timings were taken on a Linux host; this re-run was executed on a Windows
laptop, giving a second, independent CPU measurement of the same workload:

| | M3 benchmark host | This re-run |
|---|---|---|
| Platform | Linux, 8 logical cores | Windows 10.0.26300, 8 logical cores |
| CPU | x86_64 | Intel64 Family 6 Model 165 Stepping 2 |
| Embedding, mean | 0.80 s/img | **2.95 s/img** (median 1.84 s) |
| Decoder, click | 38.4 ms | **80.3 ms** |
| Decoder, box | 84.0 ms | **78.4 ms** |
| torch | 2.5.1+cpu | 2.5.1+cpu |

Mask quality is bit-for-bit comparable across the two machines while latency differs by up to ~3.7×.
That is the expected and reassuring pattern — the model is deterministic, the clock is not — and it
reinforces the central latency finding: **the embedding cost is the part of the loop that varies
with hardware and the part a human feels**, which is why the tool caches and prefetches embeddings
rather than optimising the decoder. It also means the absolute latency figures in the report should
be read as "this class of laptop CPU", not as a property of the method.

### 3.3 The earlier M1 reference run

`outputs/m1_demo/demo_summary.json` holds the original M1 run and is kept for provenance. It is
**not comparable** to the M3 benchmark and must not be quoted next to it:

| | M1 reference run | M3 benchmark |
|---|---|---|
| Split | `dev` | `test` |
| Images / instances | 20 / 48 | 350 / 828 |
| mIoU, 1 click | 0.545 | 0.600 |
| mIoU, box | 0.845 | 0.828 |
| Embedding | 4.03 s/img | 0.80 s/img |
| Machine | Windows laptop, 8 logical cores | Linux, 8 logical cores |

The split, the sample size and the machine all differ, so the differences above measure those
things, not the method. This is exactly the kind of apples-to-oranges comparison the re-run in §3
exists to avoid.

---

## 4. Measured: what our interaction design is worth

The useful part of "ours vs. stock" is not a separate system — it is the set of interaction choices,
and those are measured per-axis on all 828 objects by ablations A1 and A2:

| Stock behaviour | mIoU | Our alternative | mIoU | Gain |
|---|---|---|---|---|
| 1 positive click (`multimask`, best score) | 0.600 | box only | 0.828 | **+0.228** |
| 1 positive click | 0.600 | box + 1 click | 0.862 | **+0.262** |
| 1 positive click | 0.600 | 3 clicks (logits fed back) | 0.838 | **+0.238** |
| `multimask_output=False` | 0.600 | `multimask`, model's best score | 0.600 | +0.001 |
| `multimask`, model's best score | 0.600 | oracle best of the same 3 (`m` key, upper bound) | 0.780 | **+0.180** |

Sources: `outputs/tables/m3_ablation_a1.csv`, `outputs/tables/m3_ablation_a2.csv`.

Two conclusions the stock comparison supports:

1. **Prompt type dominates.** Moving from the stock single click to a box is worth +0.228 mIoU —
   far more than any model-side change we tested (checkpoint size, ablation A3, is worth +0.011).
2. **The stock candidate-selection rule leaves 0.180 mIoU unclaimed.** Enabling `multimask_output`
   and trusting the model's score is worth almost nothing (+0.001) over a single mask, but the right
   mask is usually already among the three candidates. The oracle row is an **upper bound** that
   consults ground truth and is not deployable; its value is that it prices the `m` key, which lets
   a human approximate that choice by eye.

---

## 5. Not measured: Meta's hosted web demo

### 5.1 Why no number is reported

The official SAM 2 demo is a hosted web application. Benchmarking against it was planned at M1 and
**abandoned deliberately** once the confounds were clear. A measured IoU or timing from it would
differ from ours for at least five reasons simultaneously, none of which we can hold fixed:

1. **Different checkpoint.** The demo serves a larger Hiera variant, not `hiera_tiny`. Our A3
   ablation shows even Tiny→Small changes quality; Tiny→Large is a bigger and unquantified step.
2. **Different hardware.** Server GPU vs. our 8-core laptop CPU. Every latency number would measure
   their datacentre, not the method — and CPU-only operation is a stated constraint of this project
   (compute tier: CPU-OK).
3. **Unknown post-processing.** The demo's served masks may be refined, smoothed or upscaled; the
   pipeline is not documented and not inspectable.
4. **Video-oriented interface.** SAM 2's demo is built around video object tracking. Its
   single-image path is not the primary workflow and does not map onto our per-object annotation
   protocol.
5. **No batch access and no ground-truth scoring.** Scoring 828 objects would mean 828 manual
   browser interactions, with mask export in a format we would have to re-align to COCO RLE by hand.
   Human operation of a UI would also entangle operator skill with model quality — the exact
   confound the counterbalanced study is designed to remove.

Reporting a figure under those conditions would be measuring "a large model on a GPU behind an
unknown pipeline" and labelling it "the stock demo". We decline to do that, and §3–§4 report the
comparison that *is* attributable instead.

### 5.2 What was observed qualitatively

Team members used the public demo informally to sanity-check that our tool's behaviour is
recognisably the same family of model. Observations, recorded as observations and **not as
measurements**:

- The part-vs-whole ambiguity on a single click is present in the hosted demo too; it is a property
  of promptable segmentation, not of our checkpoint or our wrapper.
- The hosted demo also exposes multiple candidate masks for an ambiguous click, which independently
  supports the design decision behind our `m` key (ablation A2).
- Boundary quality on thin structures appears better in the hosted demo, consistent with a larger
  checkpoint — but this is an impression from a handful of images with no ground-truth scoring, and
  no number is attached to it.

No screenshots of the hosted demo are redistributed, and no quantitative claim in the report or the
slides rests on anything in this subsection.

---

## 6. Manual-baseline comparison

The manual-polygon baseline — the comparison that actually matters for an annotation tool — **was**
fully measured, in the same window and under the same conditions as the tool, and is reported in
§6 of `report/m3_final.pdf`:

| Study | Annotators | Objects | Median manual | Median tool | Speed-up | mIoU manual / tool |
|---|---|---|---|---|---|---|
| M2 pilot (S1/S2, seed 42) | 3 | 90 | 19.8 s | 3.9 s | 5.05× [3.22, 9.01] | 0.610 / 0.669 |
| M3 sessions (S3/S4, seed 43) | 1 (target 3–5) | 43 | 17.7 s | 3.3 s | 5.37× [3.86, 7.25] | 0.580 / 0.702 |

The two sets share no image, so the second is an independent replication. See
`docs/user_study_protocol.md` for the design and `report/m3_final.pdf` §6 for the analysis and the
limitations of the current sample size.

---

## 7. Reproducing this comparison

```powershell
# stock settings, same data as the main benchmark
.\run.ps1 python -m annotool.sam.demo_inference --split test --n-images 350 --no-overlays --out outputs/stock_demo

# the per-axis interaction ablations
.\run.ps1 ablations        # -> outputs/tables/m3_ablation_a1.csv, a2.csv

# the manual baseline
.\run.ps1 study P2 polygon practice     # etc., see docs/study_session_commands.md
.\run.ps1 python -m annotool.eval.user_study_stats --sessions outputs/study_sessions
```
