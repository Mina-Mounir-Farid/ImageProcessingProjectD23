# Milestone 2 - Student File Assignments

This guide assigns Phase 2 work for Project 23, Team D23-G1. Phase 2 files live at the
repository root; there is no separate `phase2/` directory. The split follows the course
catalog and the M2 progress-report rubric. File counts are not a measure of effort: each
student owns one substantial workstream and contributes to the shared report and pipeline.

## M2 goals and grading

The course defines M2 as **Implementation and Preliminary Results** (Week 6, 35%).
Project 23's catalog deliverable is a progress report and a working tool demo. The report
and code should show:

- a working SAM 2 / manual-polygon annotation tool with mask export and session logging;
- a reproducible GrabCut baseline and preliminary SAM 2 vs. GrabCut evaluation;
- a manual-vs-tool timing pilot, with its limits stated honestly;
- fixed data splits and seeds, pinned dependencies, tests, and generated results;
- an explicit M1 MVP status, deviations, and M3 plan.

The M2 rubric assigns points to baseline reproduction (20), core method (25), quantitative
results (20), experimental rigor (15), progress against the M1 plan (10), and report quality
(10).

## Student A - Data and Baseline Lead

**Primary responsibility:** reproducible data/timing setup, GrabCut baseline, and organizing
the manual-polygon timing pilot. Student A coordinates the pilot; all three students
participate as annotators.

Own and submit changes to:

- `src/annotool/baselines/__init__.py`
- `src/annotool/baselines/grabcut.py`
- `tests/test_grabcut.py`
- `src/annotool/data/make_timing_tasks.py`
- `tests/test_timing_tasks.py`
- `data/subset/timing_tasks.json` (generated from the fixed seed and config)
- `docs/annotator_instructions.md`
- `docs/timing_session_commands.md`
- `scripts/check_env.py` (environment and timing-task checks)
- `pyproject.toml`, `.gitignore`, `requirements.txt`, and `requirements.lock.txt` when
  setup/dependency changes are needed; retain the fixed SAM 2 commit pin
- The `seed`, data paths, `grabcut`, and `timing` settings in `configs/default.yaml`

In shared documents, Student A authors the setup/data, baseline, and timing-protocol
contributions in `README.md` and `report/m2_progress.tex`. Each student commits only the
timing-session logs produced under their actual pseudonymous annotator ID, in
`outputs/sessions/` (`.jsonl` and matching `_results.json` files). Do not infer the
A1/A2/A3-to-student mapping from the IDs; agree and record that mapping with the team.

## Student B - Model and Interactive Tool Lead

**Primary responsibility:** the working OpenCV annotation interface, including SAM prompts,
manual polygons, session logging, resume behavior, and COCO-format export.

Own and submit changes to:

- `src/annotool/tool/annotate.py`
- `src/annotool/tool/state.py`
- `src/annotool/tool/render.py`
- `src/annotool/tool/session_log.py`
- `src/annotool/tool/demo_autoplay.py`
- `src/annotool/viz.py`
- `src/annotool/sam/predictor.py` and the existing SAM 2 tool integration
- `tests/test_tool_state.py`
- `tests/test_session_log.py`
- `docs/ui_design.md`
- The `tool` settings in `configs/default.yaml`

In shared documents, Student B authors the interactive-tool and implementation sections of
`README.md` and `report/m2_progress.tex`. Student B also commits their own pseudonymous
timing-session logs as described above.

## Student C - Evaluation and Integration Lead

**Primary responsibility:** reproducible automated evaluation, analysis, result generation,
and integration of the M2 progress report.

Own and submit changes to:

- `src/annotool/eval/metrics.py`
- `src/annotool/eval/simulate_clicks.py`
- `src/annotool/eval/run_auto_eval.py`
- `src/annotool/eval/make_tables.py`
- `src/annotool/eval/make_figures.py`
- `src/annotool/eval/timing_analysis.py`
- `src/annotool/eval/report_utils.py`
- `src/annotool/eval/report_numbers.py`
- `tests/test_metrics.py`
- `tests/test_simulate_clicks.py`
- `tests/test_tables.py`
- `tests/test_report_numbers.py`
- `docs/evaluation_protocol.md`
- `scripts/run_m2.ps1`, `scripts/run_m2.sh`, and `scripts/finish_m2.ps1`
- Generated automated-evaluation data:
  - `outputs/auto_eval/test/per_instance.csv`
  - `outputs/auto_eval/test/embed_times.csv`
  - `outputs/auto_eval/test/done_images.txt`
  - `outputs/auto_eval/test/run_meta.json`
- Generated result tables and figures:
  - `outputs/tables/m2_*`
  - `outputs/figures/m2_*.png`
  - matching files under `report/tables/` and `report/figures/`
- `report/generated/m2_numbers.tex`, `report/m2_progress.tex`, and the compiled
  `report/m2_progress.pdf`

In shared documents, Student C authors the evaluation/results sections of `README.md` and
integrates the M2 report. Student C analyzes the pseudonymous session logs; the students
who conducted those sessions remain responsible for supplying their own logs.

## Shared files and integration

These are coordinated files, not separate duplicate assignments:

- `configs/default.yaml`: A owns data, seed, GrabCut, and timing settings; B owns tool
  settings; C owns evaluation settings. Coordinate changes and review the merged config.
- `README.md`: A contributes setup/data/baseline/timing, B contributes tool instructions,
  and C contributes evaluation/report instructions and integrates the final document.
- `report/m2_progress.tex`: A contributes baseline/timing, B contributes implementation,
  and C integrates results and the report. All students verify the completed-work table,
  challenges, and claims before submission.
- `report/references.bib`: all students contribute needed references; C integrates the
  bibliography and compiles the report.
- `outputs/sessions/`: commit pseudonymous session data only. Keep the ID-to-student
  mapping agreed within the team and do not put real names in filenames or logs.

## Commit these artifacts; exclude local/large files

Commit source, tests, docs, report sources/PDF, `data/subset/timing_tasks.json`, the four
automated-evaluation files listed above, generated M2 tables/figures, and the pseudonymous
timing logs and result JSON files. These are needed to reproduce the report.

Do **not** commit `.venv/`, downloaded `data/coco/` images/annotations, checkpoint files,
generated overlays or `_cache` folders, or LaTeX auxiliary files. The repository
`.gitignore` excludes these local or regenerable artifacts.

## Current preparation checks and submission follow-up

The integrated M2 pipeline has been run from the repository root: 46 tests pass, the
automated results cover all 350 test images (828 instances), and the timing analysis
contains 45 manual and 45 tool-assisted objects. The current report data records 30 paired
objects and no skipped timed objects.

Before submitting, confirm the exact course deadline and verify the M2 completed-work table
against what each student actually did. In the current session archive, practice logs are
present for A1 only; practice logs for A2 and A3 are absent. Confirm whether those sessions
occurred outside the committed logs, or revise the report's practice statement. Do not
claim practice or contributions without confirmation.
