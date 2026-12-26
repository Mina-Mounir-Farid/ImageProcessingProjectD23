# System Usability Scale (SUS) questionnaire

Source: Brooke, J. (1996). *SUS: A "quick and dirty" usability scale.* In P. Jordan et al. (Eds.), Usability Evaluation in Industry, 189–194. London: Taylor & Francis.

Participant ID (pseudonymous): ________  Date: ________

Please answer about the **SAM 2 annotation tool**. For each statement, tick one box from 1 (strongly disagree) to 5 (strongly agree). Answer every item, even if you are unsure; pick the one closest to your feeling.

| # | Statement | 1 Strongly disagree | 2 | 3 | 4 | 5 Strongly agree |
|---|---|---|---|---|---|---|
| 1 | I think that I would like to use this system frequently. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 2 | I found the system unnecessarily complex. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 3 | I thought the system was easy to use. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 4 | I think that I would need the support of a technical person to be able to use this system. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 5 | I found the various functions in this system were well integrated. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 6 | I thought there was too much inconsistency in this system. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 7 | I would imagine that most people would learn to use this system very quickly. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 8 | I found the system very cumbersome to use. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 9 | I felt very confident using the system. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 10 | I needed to learn a lot of things before I could get going with this system. | ☐ | ☐ | ☐ | ☐ | ☐ |

Comments (optional): ______________________________________________

## Scoring
Odd items (1, 3, 5, 7, 9) are positive, even items (2, 4, 6, 8, 10) are negative.

```
SUS = 2.5 * ( sum_{odd i} (q_i - 1) + sum_{even i} (5 - q_i) )
```

The score ranges from 0 to 100 (it is **not** a percentage). Examples: all answers 3 → 50; odd items 5 and even items 1 → 100; all answers 5 → 50 (agreeing with the negative items lowers the score).
A score around 68 is often cited as an average usability benchmark (Bangor et al., 2008).

Enter answers in `outputs/study_sessions/sus.csv` (header in `outputs/study_sessions/sus_template.csv`:
`participant_id,q1,...,q10,notes`). Scores are computed by `python -m annotool.eval.user_study_stats`.
