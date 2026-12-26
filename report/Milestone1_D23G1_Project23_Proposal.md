CSE 681 — Digital Image Processing & Video Processing (F26)

Instructors: Hazem Abbas & Mahmoud Khalil

Graduate Team Project

**Milestone 1 — Project Proposal & Literature Review**

**Prompt-Driven Interactive Segmentation**

**as a Dataset-Annotation Tool**

**Team D23 — Group 1**

Mina Mounir Farid Gendi — 2501253

Mohamed Emad ElDein Mahmoud Mohamed Hendy — 2400045

Ahmed Ayman Ahmed Ali Mohamed — 2400005

Project 23 (Catalogue) — Compute tier: CPU-OK

Submission date: 2 November 2026

# Table of Contents

[Table of Contents 2](#table-of-contents)

[Team Members 3](#team-members)

[Abstract 3](#abstract)

[1\. Problem Statement & Motivation 3](#1-problem-statement--motivation)

[2\. Related Work 3](#2-related-work)

[3\. Dataset & Baseline Plan 4](#3-dataset--baseline-plan)

[4\. Proposed Method 5](#4-proposed-method)

[5\. Feasibility & Compute Plan 5](#5-feasibility--compute-plan)

[5.1 Minimum Viable Deliverable (MVP) 5](#51-minimum-viable-deliverable-mvp)

[5.2 Stretch Goal 5](#52-stretch-goal)

[6\. Risk Assessment 6](#6-risk-assessment)

[7\. Work Breakdown 6](#7-work-breakdown)

[AI-Tool Usage Disclosure 7](#ai-tool-usage-disclosure)

[References 6](#references)

# Team Members

| **Full Name**                             | **Student ID** | **Role**                                  |
| ----------------------------------------- | -------------- | ----------------------------------------- |
| Mina Mounir Farid Gendi                    | 2501253        | Student A — Data & Baseline Lead          |
| Mohamed Emad ElDein Mahmoud Mohamed Hendy | 2400045        | Student B — Model/Algorithm Lead          |
| Ahmed Ayman Ahmed Ali Mohamed             | 2400005        | Student C — Evaluation & Integration Lead |

# Abstract

Building a segmentation dataset is expensive mainly because of the manual labour of drawing accurate object masks by hand. This project builds a small, prompt-driven interactive annotation tool on top of the frozen SAM 2 foundation model: an annotator supplies a few simple prompts (a click or a bounding box) and the model returns a pixel-level mask, which the annotator can quickly accept or correct. We will test the tool on a fixed 400-image subset of COCO val2017 and score the predicted masks against the existing COCO ground-truth masks using Intersection-over-Union (IoU) and Number-of-Clicks (NoC) under an automated, simulated-click protocol, compare them against the classical GrabCut algorithm, and measure how much human annotation time is saved compared with manual polygon labelling. The whole pipeline is inference-only and runs on a laptop-class CPU. The deliverable is a reproducible tool together with a fair, documented comparison of annotation speed and mask quality against manual and classical baselines.

# 1. Problem Statement & Motivation

Segmentation is one of the central topics of this course (Week [TODO: week number] — image segmentation): separating an image into meaningful regions sits directly on top of the thresholding, region-growing, graph-based, and morphological operations covered in the region-based image-processing weeks. In practice, the biggest bottleneck in applying segmentation at scale is not the algorithm but the data: supervised segmentation models need large sets of images with pixel-accurate masks, and producing those masks by hand (clicking out a polygon vertex by vertex) is slow, tedious, and error-prone — the COCO authors report roughly 22 worker-hours per 1,000 instance segmentations, i.e. about 79 s per object [5], a figure echoed by later large-scale annotation studies [7]. Classical interactive methods such as GrabCut [6] reduce this effort but struggle on cluttered scenes and low-contrast boundaries. Recent promptable foundation models such as SAM 2 can turn a single click or box into a high-quality mask in one forward pass, which suggests a practical way to cut annotation cost dramatically. Our project asks a concrete, measurable question: if we wrap SAM 2 in a minimal interactive tool, how much annotation time do we actually save, and how good are the resulting masks compared with hand-drawn ground truth? This connects the course's segmentation material to a real, reproducible dataset-annotation workflow.

# 2. Related Work

| **Reference**               | **Year** | **Relevance to this project**                                                                                                                                              |
| --------------------------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ravi et al. \[1\]           | 2024     | SAM 2 is the promptable segmentation backbone we use frozen; defines the click/box prompt interface at the core of our tool.                                               |
| Kirillov et al. \[2\]       | 2023     | Original Segment Anything model; establishes promptable segmentation and the ambiguity-aware multimask output we rely on for refinement.                                   |
| Ke et al. \[3\]             | 2023     | Segment Anything in High Quality (HQ-SAM); shows where SAM masks are imprecise on fine boundaries — informs our mask-quality evaluation and possible stretch improvements. |
| Sofiiuk et al. (RITM) \[4\] | 2022     | Click-based interactive segmentation prior to SAM; defines the click-efficiency / NoC evaluation methodology we adapt for measuring annotation effort.                     |
| Lin et al. (COCO) \[5\]     | 2014     | Provides the images and the ground-truth instance masks we score against, the mask-IoU convention, and the ~79 s/instance manual polygon-annotation cost we use as a literature anchor. |
| Rother et al. (GrabCut) \[6\] | 2004   | Classical graph-cut interactive segmentation from a box; our reproducible, course-aligned algorithmic baseline.                                                           |
| Benenson et al. \[7\]       | 2019     | Large-scale study of interactive annotation with real human annotators; informs our timing protocol and the gap between simulated and real clicks.                        |
| Xiong et al. (EfficientSAM) \[8\] | 2024 | Lightweight SAM variant for low-compute settings; motivates our checkpoint-size (accuracy vs. CPU latency) ablation.                                                 |

The two Segment Anything papers \[1, 2\] are the foundation of our tool: they show that a single frozen model can turn sparse prompts (points, boxes) into high-quality masks across many object categories, which is exactly the capability a fast annotation tool needs. EfficientSAM \[8\] shows that much smaller encoders retain most of SAM's quality, which matters for a CPU-only tool and motivates comparing the SAM 2 Tiny and Small checkpoints.

HQ-SAM \[3\] is useful because it documents where SAM-style masks tend to be weakest — thin structures and fine boundaries — which tells us what to look for when we compare predicted masks against COCO ground truth and gives us a concrete direction for the stretch goal.

RITM \[4\] predates SAM but is important for a different reason: the interactive-segmentation literature measures effort in Number-of-Clicks (NoC) to reach a target IoU using an automatic "robot" clicker that always clicks the centre of the largest error region. We adopt the same simulated-click protocol so that mask quality vs. effort can be measured automatically and reproducibly on hundreds of objects, independent of human variability. Benenson et al. \[7\] show, however, that real annotators behave differently from simulated ones, which is why we complement the simulation with real, timed human annotation.

GrabCut \[6\] is the classical counterpart: it models foreground/background colour with Gaussian mixtures and solves a graph cut initialised from a box, so it is a natural, fully reproducible baseline that ties the project to the course's graph-based and region-based segmentation material. Finally, COCO \[5\] supplies both the evaluation images and the human-drawn masks that serve as our ground truth, and its reported polygon-annotation cost anchors our manual baseline. Taken together, these works let us frame the project as an applied, well-grounded comparison rather than a from-scratch model-building effort.

# 3. Dataset & Baseline Plan

We will use a subset of the COCO 2017 validation split (val2017). The COCO annotations are released by the COCO Consortium under a Creative Commons Attribution 4.0 licence, while the images themselves come from Flickr and remain subject to their individual Flickr licences (recorded per image in the annotation file) and the COCO Terms of Use; use for a non-commercial course research project is permitted with attribution. Many images contain people, so no identifiable individuals will be singled out in demos or reports beyond what the licences permit.

**Subset selection (fully scripted, seed = 42):** (i) keep instances with `iscrowd = 0` and mask area ≥ 32² = 1,024 px (COCO "medium" and "large" objects); (ii) keep images with at least one such instance; (iii) randomly draw 400 images and up to 3 eligible instances per image; (iv) split into a 50-image *dev* set (protocol tuning, practice rounds) and a 350-image *test* set (all reported numbers). Only the annotation file (~241 MB) and the 400 selected images are downloaded. The image IDs, instance IDs, selection script, and seed are committed to the repository.

**Baselines.** (i) *Manual polygon annotation* of the same objects, timed in the same tool and anchored to COCO's ~79 s/instance figure \[5\]; (ii) *GrabCut* \[6\] (OpenCV, initialised from the object's bounding box) as a classical algorithmic baseline for mask quality; and (iii) the *stock SAM 2 image-predictor demo* as a reference for what an off-the-shelf tool already provides (features and workflow).

**Metrics.** Mean IoU (mIoU) vs. COCO ground truth; mIoU after *k* simulated clicks (k = 1, 3, 5); Number-of-Clicks to reach 85 % / 90 % IoU (NoC@85, NoC@90, capped at 20 clicks); mean/median human annotation time per object and speed-up vs. manual; number of interactions per accepted mask; and per-image embedding / per-prompt latency on CPU. Human timing starts when the target object is shown (after the image embedding is ready; model latency is logged separately) and stops when the annotator accepts the mask.

| **Dataset**  | **Subset used**                                                                                 | **Link**                   |
| ------------ | ----------------------------------------------------------------------------------------------- | -------------------------- |
| COCO val2017 | 400 images (50 dev / 350 test), ≤3 instances/image, seed = 42, `iscrowd=0`, area ≥ 1,024 px | <https://cocodataset.org/> |

# 4. Proposed Method

The tool is a thin interactive layer around a frozen SAM 2 image predictor. The pipeline for annotating one object is:

(1) Load an image and compute its SAM 2 embedding once (cached, so later prompts are fast).

(2) The annotator supplies a prompt — a single foreground click, optionally a background click, or a bounding box drawn over the object.

(3) SAM 2 returns one or more candidate masks (multimask output); the tool shows the top candidate overlaid on the image.

(4) The annotator accepts the mask or adds one more corrective click; the tool records how many prompts were used and the elapsed time.

(5) The accepted mask is exported in COCO format (binary mask / RLE) so it can be scored directly against ground truth.

The UI itself will be deliberately minimal — a single OpenCV desktop window (mouse callbacks): left click = foreground point, right click = background point, drag = box, plus keys for accept / undo / next / cycle candidate masks. The same window also offers a *manual polygon mode*, so manual and tool-assisted timings are measured under identical conditions.

Alongside the interactive tool we build two automated components: (a) a **simulated clicker** following the RITM/SAM protocol — the first click is placed at the interior point of the ground-truth mask farthest from its boundary (distance-transform maximum), and each subsequent click is placed at the centre of the largest current error region (positive for missed foreground, negative for false foreground), with the previous mask logits fed back to SAM 2; and (b) the **GrabCut baseline** run from the same ground-truth box. What is new relative to the "just run the stock demo" baseline is the integration: automatic logging of prompts and time, batch processing of a defined COCO subset, and a built-in evaluation step that reports IoU-vs-ground-truth and number-of-clicks alongside a manual-timing comparison. In other words, the contribution is a measured annotation workflow and its evaluation, not a new segmentation network — the network is used frozen exactly as the literature recommends.

# 5. Feasibility & Compute Plan

Compute tier: CPU-OK (inference only). SAM 2 is used as a frozen, pretrained checkpoint — nothing is trained from scratch. We will use the SAM 2.1 Hiera-Tiny checkpoint by default and Hiera-Small only for the checkpoint ablation. On the reference laptop-class machine (8-core CPU, 16 GB RAM) a single image embedding takes on the order of a few seconds on CPU, and each subsequent prompt is near-instant because the embedding is cached. The automated evaluation (350 test images, ≤1,050 objects, up to 20 simulated clicks each) needs one embedding per image plus cheap decoder calls, i.e. well under a few hours of CPU time per full run; GrabCut runs in about a second per object. The whole project therefore fits the 9-week window with large margin. A free Colab/Kaggle T4 session is available as an optional speed-up for the batch (non-interactive) evaluation but is not required. Software: Python 3.11, PyTorch (CPU build), the official `sam2` package, OpenCV, pycocotools, NumPy/SciPy/pandas/Matplotlib, with versions pinned in `requirements.txt`.

## 5.1 Minimum Viable Deliverable (MVP)

A working single-click / single-box annotation tool that runs frozen SAM 2 on our fixed COCO val2017 subset, exports masks in COCO format, and produces a valid comparison: mean mask-IoU against ground truth for SAM 2 (1 click and box prompt) vs. GrabCut on at least 100 test images, plus a timing comparison (tool-assisted vs. manual polygon) on a hand-timed sample of about 30 objects. This alone is a complete, reportable result against the baseline.

## 5.2 Stretch Goal

If the MVP is on track by Week 5–6: (i) multi-click refinement with the ambiguity (multimask) selector and previous-mask feedback, reported as full mIoU-vs-clicks and NoC@85/90 curves on the whole test set; (ii) a counterbalanced user study with 3–5 annotators measuring real per-object time savings; (iii) ablations on prompt type (click / box / box + click), multimask selection strategy, checkpoint size (Hiera-Tiny vs. Small: accuracy vs. CPU latency), and classical morphological post-processing of the predicted mask (opening/closing, hole filling, largest connected component); and (iv) a boundary-quality analysis (Boundary IoU) to test HQ-SAM's observation \[3\] on our data.

# 6. Risk Assessment

**Risk 1 — SAM 2 CPU inference is too slow for comfortable interaction.**

Mitigation: use the smallest checkpoint and cache each image's embedding so only the first prompt pays the cost (the encoder cost is fixed because SAM 2 resizes every input to 1024 × 1024); compute the next image's embedding in the background while the annotator works on the current one; fall back to a free Colab/Kaggle GPU for the batch evaluation if needed.

**Risk 2 — COCO ground-truth masks are polygon-based and sometimes coarse, so a "low" IoU may reflect imperfect ground truth rather than a bad prediction.**

Mitigation: filter out crowd and very small instances, report IoU per category and with qualitative overlays, and clearly state this limitation; where useful, spot-check disagreements by hand so the comparison stays fair.

**Risk 3 — Windows/dependency setup issues with SAM 2.**

Mitigation: install the CPU build of PyTorch first and install `sam2` without its optional CUDA extension, pin versions in requirements.txt, document the install steps in the README, and keep a known-good Colab notebook as a reproducible fallback environment for the batch evaluation.

**Risk 4 — Human timings are confounded by learning and memory effects (an annotator who has already seen an object is faster the second time).**

Mitigation: use a practice set from the dev split that is excluded from analysis; split the timed objects into two halves and counterbalance which half each annotator labels manually vs. with the tool, so no annotator labels the same object twice; report medians and a paired non-parametric test.

**Risk 5 — Simulated clicks are more optimistic than real users \[7\].**

Mitigation: report simulated NoC/mIoU and real human timings separately, and compare the number of clicks real annotators used with the simulated NoC on the same objects.

# 7. Work Breakdown

| **Milestone** | **Student A — Mina (Data & Baseline)**                                         | **Student B — Mohamed Hendy (Model/Algorithm)**                                   | **Student C — Ahmed Ayman (Evaluation)**                                   |
| ------------- | ------------------------------------------------------------------------------ | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| **M1 (Wk 3)** | Set up environment and repository; script the COCO val2017 subset (seed, filters, dev/test split) and ground-truth masks; literature table. | Design the minimal click/box-prompt UI around SAM 2; stand up the CPU inference demo (click + box → mask overlay, timings). | Define the time-to-annotate, mask-IoU, and simulated-click (NoC) evaluation protocol; set up the metrics module skeleton. |
| **M2 (Wk 6)** | Implement the GrabCut baseline; measure manual polygon-annotation time on a pilot sample; finalise baseline timing method. | Build the first working interactive tool (click/box/polygon modes, logging, COCO RLE export). | Implement the simulated clicker; produce preliminary SAM 2 vs. GrabCut IoU comparison, first tables and figures. |
| **M3 (Wk 9)** | Final manual-baseline timing, stock-demo comparison, and dataset/licence documentation. | Polish the tool (multimask cycling, refinement with previous mask, autosave/resume); checkpoint and post-processing ablation runs. | Full NoC/mIoU and time-savings analysis, user study statistics, ablation tables; assemble report and demo. |

# AI-Tool Usage Disclosure

AI coding assistants may be used for code scaffolding, debugging help, and editing prose; any such use will be disclosed in each milestone report. All reported results will be produced by the team's own runs and verified by the team. The SAM 2 model is used as a frozen, pretrained checkpoint released by Meta and is cited as such.

# References

\[1\] N. Ravi, V. Gabeur, Y.-T. Hu, et al., "SAM 2: Segment Anything in Images and Videos," arXiv:2408.00714, 2024.

\[2\] A. Kirillov, E. Mintun, N. Ravi, et al., "Segment Anything," in Proc. IEEE/CVF International Conference on Computer Vision (ICCV), 2023, pp. 4015–4026.

\[3\] L. Ke, M. Ye, M. Danelljan, et al., "Segment Anything in High Quality," in Advances in Neural Information Processing Systems (NeurIPS), 2023.

\[4\] K. Sofiiuk, I. A. Petrov, and A. Konushin, "Reviving Iterative Training with Mask Guidance for Interactive Segmentation," in Proc. IEEE International Conference on Image Processing (ICIP), 2022, pp. 3141–3145.

\[5\] T.-Y. Lin, M. Maire, S. Belongie, et al., "Microsoft COCO: Common Objects in Context," in Proc. European Conference on Computer Vision (ECCV), 2014, pp. 740–755.

\[6\] C. Rother, V. Kolmogorov, and A. Blake, "'GrabCut': Interactive Foreground Extraction Using Iterated Graph Cuts," ACM Transactions on Graphics, vol. 23, no. 3, pp. 309–314, 2004.

\[7\] R. Benenson, S. Popov, and V. Ferrari, "Large-Scale Interactive Object Segmentation with Human Annotators," in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019, pp. 11700–11709.

\[8\] Y. Xiong, B. Varadarajan, L. Wu, et al., "EfficientSAM: Leveraged Masked Image Pretraining for Efficient Segment Anything," in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024, pp. 16111–16121.
