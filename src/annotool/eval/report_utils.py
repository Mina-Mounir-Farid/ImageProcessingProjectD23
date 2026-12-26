"""Small helpers to write result tables as CSV + booktabs LaTeX (no jinja2 dependency)."""
from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Sequence

import pandas as pd

_LATEX_ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                  "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}


def tex_escape(text: str) -> str:
    return "".join(_LATEX_ESCAPES.get(c, c) for c in str(text))


def fmt(x, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def fmt_ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    if any(isinstance(v, float) and math.isnan(v) for v in (mean, lo, hi)):
        return "--"
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def protect_percent(text: str) -> str:
    """Escape a bare `%` so it cannot start a LaTeX comment.

    Cells that opt out of full escaping (escape_cells=False) still must not contain a raw `%`: in
    LaTeX it comments out the rest of the line, which silently swallows every remaining column of
    that row AND the following row. Headers like "mIoU [95% CI]" hit this, so the fix is applied
    even when the caller wants the rest of the cell left as literal LaTeX.
    """
    return re.sub(r"(?<!\\)%", r"\\%", str(text))


def to_booktabs(
    df: pd.DataFrame,
    caption: str,
    label: str,
    col_format: str | None = None,
    notes: str | None = None,
    escape_cells: bool = True,
    fit: bool = True,
) -> str:
    """Render an already-formatted (string) DataFrame as a complete table environment.

    `fit` wraps the tabular in \\resizebox so a wide table shrinks to the text width instead of
    running off the page: the ablation and by-size tables carry several "0.828 [0.818, 0.838]"
    columns and overflow the margin at any readable font size.
    """
    cols = list(df.columns)
    col_format = col_format or ("l" + "c" * (len(cols) - 1))
    head = " & ".join(rf"\textbf{{{tex_escape(c)}}}" for c in cols) + r" \\"
    body = []
    for _, row in df.iterrows():
        cells = [tex_escape(v) if escape_cells else protect_percent(v) for v in row.tolist()]
        body.append(" & ".join(cells) + r" \\")
    tabular = [
        rf"\begin{{tabular}}{{@{{}}{col_format}@{{}}}}", r"\toprule", head, r"\midrule",
        *body, r"\bottomrule", r"\end{tabular}",
    ]
    if fit:
        tabular = [r"\resizebox{\linewidth}{!}{%", *tabular, r"}"]
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        *tabular,
    ]
    if notes:
        lines.append(rf"\par\smallskip{{\footnotesize {notes}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, tex: str, out_dir: Path, name: str, report_dir: Path | None = None) -> None:
    """Write <name>.csv and <name>.tex to out_dir (and copy the .tex to report_dir/tables)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
    if report_dir is not None:
        dst = report_dir / "tables"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / f"{name}.tex", dst / f"{name}.tex")


def copy_to_report(paths: Sequence[Path], report_dir: Path, sub: str = "figures") -> None:
    dst = report_dir / sub
    dst.mkdir(parents=True, exist_ok=True)
    for p in paths:
        if Path(p).exists():
            shutil.copy2(p, dst / Path(p).name)
