# Dataset, licence and ethics statement

Project 23 · Team D23-G1 · CSE 681 — Digital Image and Video Processing

This document records exactly which data the project uses, how the subset is selected, what is and
is not redistributed in the repository, and the ethical considerations of the human study. It is the
authoritative data reference for the Milestone 3 report.

---

## 1. Source dataset

| Item | Value |
|---|---|
| Dataset | **COCO 2017, `val2017` split** (Lin et al., ECCV 2014) |
| Annotations used | `annotations/instances_val2017.json` (instance segmentation polygons) |
| Images used | `val2017` JPEGs, fetched individually by `coco_url` |
| Download source | `http://images.cocodataset.org/annotations/annotations_trainval2017.zip` (annotations), per-image `coco_url` from the annotation file (images) |
| Task | Instance segmentation (single-object interactive segmentation) |
| Our use | **Evaluation only.** No model is trained or fine-tuned on any of it. |

The annotation archive is downloaded by `scripts/download_coco_annotations.py` and the subset images
by `scripts/fetch_images.py`. Both are invoked automatically by `setup.ps1` / `setup.sh` and by
`run.ps1` / `run.sh` when the data is missing.

### Why COCO val2017

- It provides human-drawn instance polygons, which is the ground truth an annotation tool is
  supposed to reproduce, and the reference cost figure we compare against (~79 s per instance) is
  measured on the same annotation effort.
- It is freely available for research use and does not require an application or licence agreement.
- `val2017` (5 000 images) is small enough to subset reproducibly on a laptop, and — unlike
  `train2017` — is not part of SAM 2's reported training data, so we are not evaluating on
  material the frozen checkpoint was fitted to.

---

## 2. Our evaluation subset

The subset is produced deterministically by `python -m annotool.data.make_subset` from
`configs/default.yaml` (`subset:` block, `seed: 42`). The selection rules, in order:

1. **Eligible instance:** `iscrowd == 0` and `area >= 1024` px (= 32², i.e. COCO *medium* and
   *large* objects only). Crowd regions are RLE "group" annotations with no single object to click,
   and sub-32² objects are below the useful resolution of a click-driven tool.
2. **Eligible image:** has at least one eligible instance. The pool is sorted by image id so the
   starting order does not depend on JSON ordering.
3. **Draw:** `numpy.random.default_rng(42)` permutes the pool; the first **400 images** are taken.
4. **Split:** the first **50** drawn images become **`dev`**, the remaining **350** become **`test`**.
5. **Instances:** per image, up to **3** eligible instances are sampled with the same generator.

Resulting sizes:

| Split | Images | Instances | Used for |
|---|---|---|---|
| `dev` | 50 | — | tuning, annotator practice, qualitative debugging |
| `test` | 350 | **828** | **every number reported in the M2 and M3 reports** |

Size distribution of the 828 test instances (COCO buckets): **415 medium**, **413 large**, **0 small**
(small objects are excluded by the `min_area` rule above, which the report states explicitly so the
numbers are not read as whole-COCO performance). The instances span **77 of the 80 COCO categories**,
with `person` the largest at 234 instances; 22 categories carry enough instances to clear the
inclusion threshold of the per-category figure. The `dev` split holds 113 instances over 52
categories. These counts are regenerated into `data/subset/subset_stats.csv`.

Generated subset files, all committed:

```
data/subset/subset_ids.json        image ids per split + the selected ann_ids
data/subset/instances_subset.json  the COCO annotations restricted to the subset
data/subset/manifest.csv           one row per selected instance
data/subset/subset_stats.csv       per-split counts
data/subset/category_counts.csv    per-category counts
```

### Human-annotation task sets

Two further task files pin the objects shown to human annotators. They are committed so a session
can be reproduced exactly.

| File | Seed | Contents | Phase |
|---|---|---|---|
| `data/subset/timing_tasks.json` | 42 | 5 practice (dev) + S1 (15) + S2 (15) test objects | M2 timing pilot |
| `data/subset/study_tasks.json` | 43 | 5 practice (dev) + **S3 (21)** + **S4 (22)** test objects | M3 user study |

`make_study_tasks.py` excludes **every `image_id`** that appears anywhere in `timing_tasks.json`
(practice included), so no M3 participant can see an object — or even an image — that was used in
the M2 pilot. The current seed-43 file reports **zero overlap**. S3 and S4 are chosen by the
partition that best balances total object count and the medium/large ratio, and the file also
records the counterbalanced (set × mode × order) schedule for P1–P4.

---

## 3. Licences

### 3.1 Images and annotations (COCO)

- **Annotations** (`instances_val2017.json`): released by the COCO Consortium under
  **Creative Commons Attribution 4.0 (CC BY 4.0)**.
- **Images**: COCO images come from Flickr and **each image carries its own licence** (the
  `licenses` array in the annotation file, referenced per image by `license`). The set includes
  several Creative Commons variants and "no known copyright restrictions". The COCO Consortium does
  not own the images and distributes only the URLs.
- **Consequence for this repository:** we redistribute **no COCO images and no COCO annotation
  file**. `.gitignore` excludes `data/coco/`. Each user downloads the data themselves from the
  official URLs, under the licence attached to the individual image. What *is* committed is only our
  own derived metadata: lists of image ids and annotation ids, per-instance scores, and masks our
  own tool produced.
- **Attribution:** COCO is cited in the report (Lin et al., ECCV 2014) and the download scripts
  print the source URL.

### 3.2 Model checkpoints (SAM 2.1)

- `sam2.1_hiera_tiny.pt` and `sam2.1_hiera_small.pt` are released by Meta under the
  **Apache License 2.0** (the `segment-anything-2` repository licence), and are downloaded from
  `https://dl.fbaipublicfiles.com/segment_anything_2/092824/`.
- Checkpoints are **not committed** (`.gitignore` excludes `checkpoints/`); they are downloaded by
  `setup.*` / `run.*` and verified by SHA-256 in `outputs/env.txt`
  (`sam2.1_hiera_tiny.pt` → `7402e0d864fa8270…`, 156.0 MB).
- The model is used **frozen**: no training, fine-tuning, distillation or weight modification.
  The one exception to "not committed" is the public Docker image
  (`memad160/sam2-annotool:latest`), which bakes in the Apache-2.0 tiny checkpoint, as that licence
  permits.

### 3.3 Third-party code

| Component | Licence | Use |
|---|---|---|
| `sam2` (Meta) | Apache-2.0 | frozen image predictor |
| PyTorch 2.5.1 (CPU) | BSD-3-Clause | inference backend |
| OpenCV (`opencv-python`) | Apache-2.0 | GUI, GrabCut baseline, morphology |
| `pycocotools` | BSD-2-Clause | RLE encode/decode, mask area |
| NumPy / SciPy / pandas / matplotlib | BSD-3-Clause (matplotlib: PSF-like) | analysis and figures |

### 3.4 Our own code and results

Team D23-G1's source code, task files, evaluation outputs, tables, figures, report and slides are
coursework for CSE 681 and are published in the team repository for assessment and reproducibility.

---

## 4. What is committed and what is not

**Committed** (safe to redistribute):

- all source code, configuration, tests, CI and Docker definitions;
- subset *identifier* files and the two human task files;
- per-instance evaluation results (`outputs/auto_eval_m3/test/per_instance.csv`), ablation CSVs,
  tables, figures, and `outputs/env.txt`;
- pseudonymous human session logs (`A1`–`A3` pilot; `P1`–`P4` study) containing only object ids,
  timings, interaction counts and the RLE mask the annotator produced.

**Never committed** (enforced by `.gitignore` and checked before release):

```
.venv/                      local virtual environment
data/coco/                  COCO images and the downloaded annotation archive
checkpoints/*.pt            SAM 2 model weights
signed consent forms        kept by the organizers, outside the repository
participant names, e-mail, or any ID-to-name mapping
```

---

## 5. Ethics statement

### 5.1 Human participants

The project includes a small usability study in which people annotate images manually and with the
tool. It is classroom coursework, not clinical or biomedical research, and involves no sensitive
personal data; the team nonetheless follows standard informed-consent practice.

1. **Informed consent.** Every participant reads and signs `docs/consent_form.md` before any
   session. It states the purpose, the ~30–40 minute duration, what is recorded, and the right to
   stop, skip any object, or withdraw their data before analysis, without giving a reason and
   without consequence. Participation is voluntary and unpaid; participants are not graded on it and
   no course credit depends on taking part.
2. **Approval.** Course-level approval is confirmed with the instructor before recruiting. No
   external IRB applies to this classroom exercise.
3. **Pseudonymisation at source.** The tool is invoked with a pseudonymous id (`P1`…`P4`) and writes
   that id into the log. Names, e-mail addresses, audio and video are never entered into the study
   data at all, so there is nothing to strip later. Any list linking ids to names is held by the
   organizers outside the repository, and signed consent forms are stored separately from the code.
4. **Reporting.** Results are reported in aggregate or by pseudonymous id. With only 3–5
   participants, per-participant rows are published but carry no identifying attribute (no age,
   gender, affiliation or experience level is collected or reported).
5. **Risk.** No risk beyond ordinary computer use; participants may break between objects. The SUS
   questionnaire asks about the *system*, never about the person.
6. **No fabrication.** Session logs are written only by a real session of the tool. Where a
   deliverable required a run of the analysis pipeline before participants were available, the
   artefact is stored separately and labelled as a dry run
   (`outputs/study_sessions/pipeline_demo/`, derived from the M2 pilot logs) and is never reported
   as participant evidence.

### 5.2 Image content

COCO val2017 is public web imagery and includes photographs of identifiable people — `person` is
the most frequent category in our subset (234 of 828 instances). Accordingly:

- No face recognition, person re-identification, demographic inference or any other
  person-attribute analysis is performed. The only quantity computed from a `person` instance is the
  IoU of a predicted mask against the COCO polygon.
- Figures and slides use the automatically selected qualitative examples (largest gain, median case,
  worst case) and do **not** single out an identifiable individual for illustration; where a
  selected example contains a person, it is shown as an annotation target among others, not as a
  subject.
- The report draws no conclusion about any person depicted, and the per-category table reports
  `person` purely as a segmentation-difficulty class.

### 5.3 Limitations we disclose rather than hide

- COCO polygons are crowd-sourced and coarse; they cap the attainable IoU and a careful human
  annotator does not reach IoU 1 against them (the M2 pilot's manual-polygon mIoU of 0.610 is the
  practical ceiling of this ground truth). Low-IoU cases are therefore inspected before being
  attributed to the model.
- `small` objects are excluded by construction, so our numbers are not whole-COCO numbers.
- Only medium/large, non-crowd objects on 350 images are measured; the subset is not a benchmark.
- The M2 timing pilot used three team members who already knew the tool; it is reported as a pilot,
  not as an unbiased usability result.

---

## 6. Reproducing the dataset

```powershell
.\setup.ps1                                    # venv + checkpoint + 400 COCO images
.\run.ps1 python -m annotool.data.make_subset         # regenerates data/subset/* (seed 42)
.\run.ps1 python -m annotool.data.make_timing_tasks   # M2 pilot tasks (seed 42)
.\run.ps1 python -m annotool.data.make_study_tasks    # M3 study tasks (seed 43, excludes M2 images)
```

Determinism is verified by `tests/test_reproducibility.py`, and `outputs/env.txt` records the
SHA-256 of `configs/default.yaml`, `subset_ids.json`, `timing_tasks.json` and `study_tasks.json`, so
a reviewer can confirm they regenerated byte-identical inputs.

## 7. Citation

```bibtex
@inproceedings{lin2014coco,
  title     = {Microsoft {COCO}: Common Objects in Context},
  author    = {Lin, Tsung-Yi and Maire, Michael and Belongie, Serge and Hays, James and
               Perona, Pietro and Ramanan, Deva and Doll{\'a}r, Piotr and Zitnick, C. Lawrence},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2014}
}
```
