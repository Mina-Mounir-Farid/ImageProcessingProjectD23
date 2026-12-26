# Protocol deviations and voided sessions — M3 user study

Team D23-G1 · Catalogue Project 23

This file records every session that was discarded, and why, **before** the replacement was run. It
exists so that discarding a session can never look like quietly keeping a better result. Any session
listed here is also recoverable from the git history at the commit named below.

Rule the team follows: a session may be voided only for a reason that is a property of **how the
session was run**, never a property of **the numbers it produced**. The reason must be written here
first.

---

## V1 — P1, first attempt (all four blocks)

| | |
|---|---|
| **Date** | 24 December 2026 |
| **Sessions voided** | `P1_polygon_practice`, `P1_sam_practice`, `P1_polygon_S3` (21 objects), `P1_sam_S4` (22 objects) |
| **Recoverable from** | git commit `8222dc5` |
| **Reason** | **Protocol deviation — incomplete briefing.** `docs/user_study_protocol.md` step 4 requires the annotator to be shown the controls before the practice block. The participant was not shown the box drag or the `m` candidate-cycling key, and consequently used click-only prompting for the entire timed block: `human_prompts_mean = 1.00`, `human_box_share = 0.00`. The session therefore did not exercise the interaction the tool is built around, and did not test the protocol as written. |
| **Action** | Session voided and re-run after a complete briefing covering box, negative click and `m`. |

### What the voided session had produced

Recorded here so the replacement cannot be compared favourably against a number nobody can see:

| | Voided P1 attempt |
|---|---|
| Median manual (S3, 21 obj) | 17.7 s |
| Median tool (S4, 22 obj) | 3.3 s |
| Speed-up | 5.37x [3.86, 7.25] |
| mIoU manual / tool | 0.580 / 0.702 |
| Prompts per object | 1.00 (0% boxes) |

### Outcome of the replacement session

Run the same day, after a briefing covering the box drag, the negative click and the `m` key.

| | Voided attempt | Replacement | |
|---|---|---|---|
| Objects using a box | 0 % | **68 %** | protocol deviation fixed |
| Prompts per object | 1.00 | **2.50** | |
| Median manual time | 17.7 s | 21.2 s | slower |
| Median tool time | 3.3 s | 8.8 s | slower — a box takes longer to draw than a click |
| **Speed-up** | **5.37x** | **2.41x** [1.76, 2.86] | **lower** |
| mIoU manual | 0.580 | 0.645 | higher |
| mIoU tool | 0.702 | **0.788** | higher |
| Boundary IoU tool | 0.587 | **0.640** | higher |

**The replacement produced a markedly worse headline number** — 2.41x against 5.37x — and it is
reported as the result. This is the evidence that the void was driven by the protocol breach and not
by the values: a result-driven void would have kept the 5.37x figure.

The trade-off is real and is itself a finding worth reporting: richer prompting (a box plus
corrective clicks rather than one click) costs about 5 s per object and buys +0.086 mask IoU and
+0.053 Boundary IoU. The first attempt measured the cheapest possible interaction; this one measures
the interaction the tool is actually designed around, and the honest speed-up for that mode of use
is the smaller number.

### Limitation this creates, which must be reported

The replacement session re-uses task sets S3 and S4, which this participant has **already seen**.
Familiarity with the images will reduce annotation time independently of the tool, in **both** modes.
The replacement's absolute times are therefore not comparable with the M2 pilot or with a
first-exposure participant, and the speed-up from this participant must be read as an upper bound.

Two consequences the report must state:

1. P1's replacement numbers are reported **separately flagged** as a re-run on previously seen
   images, not pooled silently with first-exposure participants.
2. P2, P3 and P4 are first-exposure and carry the weight of the study. If only P1 is available, the
   study is reported as one re-run participant, not as a clean single-participant study.

---

## Template for further entries

```
## V<n> — <participant>, <blocks>

| | |
|---|---|
| **Date** | |
| **Sessions voided** | |
| **Recoverable from** | git commit <sha> |
| **Reason** | (how the session was run — never what the numbers were) |
| **Action** | |
```

Reasons that are acceptable: tool crash that corrupted the log, interruption that invalidated the
timer, participant withdrew, briefing did not follow the protocol, wrong task set or mode launched,
participant misunderstood the target object.

Reasons that are **not** acceptable: the numbers were disappointing, the speed-up was smaller than
expected, the masks scored low, or the result did not match the ablations.
