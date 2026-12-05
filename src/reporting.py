"""Small helpers for writing Markdown reports without extra dependencies."""
import numpy as np
import pandas as pd


def fmt(v, nd=4):
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "nan"
        if v != 0 and abs(v) < 1e-4:
            return f"{v:.3e}"
        return f"{v:,.{nd}f}"
    return str(v)


def md_table(df, nd=4, index=False):
    """Render a DataFrame as a GitHub Markdown table."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v, nd) for v in row) + " |")
    return "\n".join(lines)


def md_kv(pairs, nd=4, headers=("Field", "Value")):
    # dtype=object keeps each value's own type, so integers are not shown as floats
    return md_table(pd.DataFrame(pairs, columns=list(headers), dtype=object), nd=nd)
