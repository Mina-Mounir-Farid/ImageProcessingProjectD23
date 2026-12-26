import re

import pandas as pd

# a % not preceded by a backslash: in LaTeX it starts a comment and eats the rest of the line
UNESCAPED_PCT = re.compile(r"(?<!\\)%")

from annotool.eval.make_tables import by_size_table, latency_table, main_table, noc_table
from annotool.eval.report_utils import tex_escape, to_booktabs


def _per_instance():
    rows = []
    for ann_id, image_id in [(1, 10), (2, 10), (3, 11), (4, 12)]:
        base = {"image_id": image_id, "ann_id": ann_id, "category": "cat_a" if ann_id < 3 else "cat_b",
                "size_bucket": "large" if ann_id % 2 else "medium"}
        rows.append({**base, "method": "grabcut", "k": 0, "iou": 0.6, "latency_s": 1.0})
        rows.append({**base, "method": "sam_box", "k": 0, "iou": 0.85, "latency_s": 0.05})
        curve = [0.7, 0.8, 0.88, 0.91, 0.91] if ann_id != 4 else [0.5, 0.6, 0.6, 0.7, 0.8]
        for k, v in enumerate(curve, start=1):
            rows.append({**base, "method": "sam_clicks", "k": k, "iou": v, "latency_s": 0.05})
    return pd.DataFrame(rows)


def test_main_table_rows_and_values():
    t = main_table(_per_instance(), [1, 3, 5], n_boot=200, seed=0)
    assert list(t["Method"]) == ["GrabCut (box)", "SAM 2 (box)", "SAM 2 (1 click)", "SAM 2 (3 clicks)", "SAM 2 (5 clicks)"]
    assert t.loc[0, "mIoU [95% CI]"].startswith("0.600")
    assert t.loc[1, "IoU>=0.85 (%)"] == "100.0"


def test_noc_table():
    t, raw = noc_table(_per_instance(), [0.85, 0.90])
    assert raw["max_clicks"] == 5
    assert raw["noc85"] == (3 + 3 + 3 + 5) / 4      # instance 4 never reaches 0.85 -> counted as 5
    assert raw["nof90"] == 1


def test_latency_and_size_tables():
    df = _per_instance()
    lat = latency_table(df, pd.DataFrame({"image_id": [10, 11], "embed_s": [2.0, 4.0]}))
    assert lat.iloc[0]["Mean"] == "3.00 s"
    size = by_size_table(df, [1])
    assert "medium (n=2)" in size.columns and "large (n=2)" in size.columns


def test_booktabs_escaping():
    assert tex_escape("a_b & 50%") == r"a\_b \& 50\%"
    tex = to_booktabs(pd.DataFrame({"x_y": ["1%"]}), "cap", "tab:x")
    assert r"\textbf{x\_y}" in tex and r"1\%" in tex and r"\toprule" in tex


# --------------------------------------------------------------------------- LaTeX safety
def test_bare_percent_is_escaped_even_when_cells_are_not_escaped():
    """Regression: a raw % comments out the rest of the row AND eats the next one.

    outputs/tables/m3_user_study.tex carried rows like "Mask IoU [95% CI] & 0.640 ... \\\\", so
    every value in those rows vanished from the compiled PDF while the table still looked present.
    """
    import pandas as pd

    from annotool.eval.report_utils import protect_percent, to_booktabs

    assert protect_percent("mIoU [95% CI]") == r"mIoU [95\% CI]"
    assert protect_percent(r"already \% escaped") == r"already \% escaped"
    assert protect_percent("50% and 60%") == r"50\% and 60\%"

    df = pd.DataFrame([{"Metric": "Mask IoU [95% CI]", "Manual": "0.640", "Tool": "0.710"}])
    tex = to_booktabs(df, "cap", "tab:x", escape_cells=False)
    row = next(line for line in tex.splitlines() if line.startswith("Mask IoU"))
    assert r"\%" in row and "0.640" in row and "0.710" in row
    # no unescaped % anywhere in the emitted table
    assert not UNESCAPED_PCT.search("\n".join(
        line for line in tex.splitlines() if not line.endswith("{%")))


def test_wide_tables_are_fitted_to_the_text_width():
    import pandas as pd

    from annotool.eval.report_utils import to_booktabs

    df = pd.DataFrame([{f"c{i}": f"0.828 [0.818, 0.838]" for i in range(8)}])
    assert r"\resizebox{\linewidth}" in to_booktabs(df, "cap", "tab:w")
    assert r"\resizebox" not in to_booktabs(df, "cap", "tab:w", fit=False)


def test_committed_tables_have_no_unescaped_percent():
    """Every generated .tex in report/tables must be free of the comment-eating bug."""
    from annotool.config import ROOT

    bad = []
    for p in sorted((ROOT / "report" / "tables").glob("*.tex")):
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if line.rstrip().endswith("{%"):          # \resizebox{...}{!}{% is intentional
                continue
            if UNESCAPED_PCT.search(line):
                bad.append(f"{p.name}:{n}")
    assert not bad, f"unescaped % in generated tables: {bad}"
